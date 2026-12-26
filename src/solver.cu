// Sparse-grid CUDA backend. It runs the same kernels as the CPU reference.
//
// Every step activates the 4^3 blocks that particles touch. Every SORT_EVERY
// steps the particles are binned by block so that neighbors share cache lines.
// Binning moves one attribute at a time through a scratch buffer, which costs
// 40 bytes per particle instead of a second copy of the whole state.
#include <algorithm>
#include <climits>

#include "cuda_buffer.h"
#include "mpmlab/solver.h"

namespace mpm {
namespace {

constexpr int SORT_EVERY = 32;

struct AtomicAdd {
    Node* grid;
    __device__ void operator()(long long k, Node a) const {
        atomicAdd(&grid[k].px, a.px);
        atomicAdd(&grid[k].py, a.py);
        atomicAdd(&grid[k].pz, a.pz);
        atomicAdd(&grid[k].m, a.m);
    }
};

// Claims a slot for a block the first time any thread touches it. When the
// list is full the counter still advances, so the host learns the real need.
struct Activate {
    int* table;
    long long* active;
    int* count;
    int capacity;
    __device__ void operator()(int, long long block) const {
        if (table[block] != -1) return;
        if (atomicCAS(&table[block], -1, -2) != -1) return;
        const int slot = atomicAdd(count, 1);
        if (slot < capacity) {
            active[slot] = block;
            table[block] = slot;
        }
    }
};

#pragma nv_exec_check_disable
template <class Fn>
__device__ void touch(const Params& p, Vec3 x, Fn fn) { for_blocks(p, make_stencil(p, x), fn); }

__global__ void release_kernel(int* table, const long long* active, int n) {
    const long long i = thread_id();
    if (i < n) table[active[i]] = -1;
}

__global__ void activate_kernel(Params p, const Vec3* x, long long n, Activate a) {
    const long long i = thread_id();
    if (i < n) touch(p, x[i], a);
}

__device__ int home_slot(const Params& p, const int* table, Vec3 x) {
    const Stencil s = make_stencil(p, x);
    return table[block_index(p, s.i >> 2, s.j >> 2, s.k >> 2)];
}

__global__ void histogram_kernel(Params p, const Vec3* x, long long n, const int* table, int* bins) {
    const long long i = thread_id();
    if (i < n) atomicAdd(&bins[home_slot(p, table, x[i])], 1);
}

__global__ void order_kernel(Params p, const Vec3* x, long long n, const int* table, int* offsets,
                             int* order) {
    const long long i = thread_id();
    if (i < n) order[atomicAdd(&offsets[home_slot(p, table, x[i])], 1)] = (int)i;
}

template <class T>
__global__ void gather_kernel(const T* from, const int* order, long long n, T* to) {
    const long long i = thread_id();
    if (i < n) to[i] = from[order[i]];
}

__global__ void identity_kernel(int* id, long long n) {
    const long long i = thread_id();
    if (i < n) id[i] = (int)i;
}

__global__ void p2g_kernel(Params p, ParticleView q, long long n, float dt, const int* table, Node* grid) {
    const long long i = thread_id();
    if (i < n) p2g(p, q, i, dt, table, AtomicAdd{grid});
}

struct AtomicSum {
    double* sums;
    __device__ void operator()(int slot, double value) const { atomicAdd(&sums[slot], value); }
};

__global__ void grid_kernel(Params p, Node* grid, const long long* active, long long nodes, float dt,
                            ColliderSet set, double* sums) {
    const long long n = thread_id();
    if (n >= nodes) return;
    int i, j, k;
    sparse_coords(p, active[n / BLOCK_NODES], (int)(n % BLOCK_NODES), i, j, k);
    grid_node(p, grid[n], i, j, k, dt, set, AtomicSum{sums});
}

__global__ void body_kernel(Params p, const Node* grid, const long long* active, long long nodes, float dt,
                            ColliderSet set, double* sums) {
    const long long n = thread_id();
    if (n >= nodes) return;
    int i, j, k;
    sparse_coords(p, active[n / BLOCK_NODES], (int)(n % BLOCK_NODES), i, j, k);
    body_node(p, grid[n], i, j, k, dt, set, AtomicSum{sums});
}

__global__ void g2p_kernel(Params p, ParticleView q, long long n, float dt, const Node* grid,
                           const int* table, ColliderSet set) {
    const long long i = thread_id();
    if (i < n) g2p(p, q, i, dt, grid, table, set);
}

// Non-negative floats order the same as their bits, and NaN or infinity sorts
// above every finite value once the sign bit is cleared.
__global__ void signal_kernel(Params p, ParticleView q, long long n, int* best, bool warp) {
    const long long i = thread_id();
    int bits = i < n ? __float_as_int(signal_speed(p, q, i)) & 0x7fffffff : 0;
    if (warp) {
        for (int offset = 16; offset; offset /= 2)
            bits = max(bits, __shfl_down_sync(0xffffffffu, bits, offset));
        if (threadIdx.x % 32) return;
    }
    if (i < n) atomicMax(best, bits);
}
__global__ void update_velocity(Vec3* v, const Vec3* incoming, const int* id, long long n) {
    const auto i = thread_id();
    if (i < n) v[i] = incoming[id[i]];
}

#include "snow_batch.cuh"
#include "snow_graph.cuh"

class CudaSolver final : public Solver {
public:
    explicit CudaSolver(const Params& p) : Solver(p) {
        table_.resize((size_t)table_size(p));
        table_.fill_bytes(0xff);  // every entry becomes -1
        counter_.resize(1);
        sums_.resize(MAX_COLLIDERS * BODY_SUMS);
        reserve(4096);
    }
    ScheduleStats schedule_stats() const override {
        ScheduleStats out{};
        if (reuse_ && stats_.count)
            check(cudaMemcpy(&out, stats_.data, sizeof(out), cudaMemcpyDeviceToHost), "schedule stats");
        out.batches = batches_;
        return out;
    }
    void snow_schedule(bool batch, bool reuse) override {
        if (x_.count || table_.count > active_.count)
            throw std::invalid_argument("select snow schedule before upload, at most 4096 blocks");
        batch_ = batch;
        reuse_ = reuse;
    }
    bool captured_fast_ = false, graph_ = false, device_sort_ = false;
    StepGraph single_, multi_;
    void invalidate() {
        single_.clear();
        multi_.clear();
    }
    void snow_pipeline(bool graph, bool device_sort) override {
        if (!batch_ || !reuse_ || x_.count || table_.count > 4096)
            throw std::invalid_argument("select snow batch and reuse before pipeline and upload");
        graph_ = graph;
        device_sort_ = device_sort;
    }
    ParticleView snow_device_view(float*& scales) override {
        if (!x_.count || scale_.count != x_.count)
            throw std::logic_error("initialize scales before resident exchange");
        scales = scale_.data;
        return view();
    }
    void update_blocks(int n, int* count, const Batch* b, cudaStream_t stream = nullptr) {
        Changes c{stats_.data, previous_.data, refs_.data, marked_.data, list_.data, dirty_.data};
        changed<<<groups(n), GROUP, 0, stream>>>(params_, view(), n, c, b);
        reconcile<<<1, 1, 0, stream>>>(c, table_.data, active_.data, count, b);
    }
    int advance(double time, double seconds) override {
        if (!batch_ || !x_.count)
            return Solver::advance(time, seconds);
        if (!bodies_.empty() || colliders_.size() > 1)
            throw std::invalid_argument("batch needs one translating collider or none");
        if (graph_ && captured_fast_ != fast_) {
            invalidate();
            captured_fast_ = fast_;
        }
        Track track{};
        if (!colliders_.empty()) {
            auto &keys = colliders_[0].motion;
            if (keys.empty() || keys.size() > 16)
                throw std::invalid_argument("expected 1..16 translation keys");
            for (auto &a : keys) {
                if (a.q[0] || a.q[1] || a.q[2] || a.q[3] != 1)
                    throw std::invalid_argument("batch does not support rotation");
                track.pose[track.count++] = a;
            }
        }
        int n = int(x_.count), steps = 0, period = fast_ ? 512 : SORT_EVERY;
        const double end = time + seconds;
        int nodes = groups(table_.count * BLOCK_NODES);
        Batch *d = batch_state_.data;
        while (end - time > 1e-9) {
            if (since_sort_ >= period) {
                if (device_sort_)
                    sort_device(n);
                else {
                    activate(n);
                    sort(n);
                }
                since_sort_ = 0;
            }
            ++batches_;
            Batch b{};
            b.t = time;
            b.end = end;
            b.blocks = blocks_;
            b.set = collider_views(time, 1e-5);
            if (track.count)
                b.set.item[0].phi = phi_[0].data;
            check(cudaMemcpy(d, &b, sizeof(b), cudaMemcpyHostToDevice), "start batch");
            // Predict launch count only. The device still evaluates CFL on each
            // substep. Stop here for sorting, or enqueue a tail if necessary.
            int size = int(fmin(double(period - since_sort_), fmax(1., ceil((end - time) * rate_))));
            auto q = view();
            auto submit = [&](cudaStream_t stream) {
                signal_kernel<<<groups(n), GROUP, 0, stream>>>(params_, q, n, &d->speed, fast_);
                tick<<<1, 1, 0, stream>>>(d, params_.dx, track);
                if (reuse_)
                    update_blocks(n, &d->blocks, d, stream);
                else {
                    reset_slots<<<1, GROUP, 0, stream>>>(d, table_.data, active_.data);
                    rebuild<<<groups(n), GROUP, 0, stream>>>(
                        params_, x_.data, n, d,
                        Activate{table_.data, active_.data, &d->blocks, int(active_.count)});
                }
                clear_nodes<<<nodes, GROUP, 0, stream>>>(grid_.data, d);
                scatter_batch<<<groups(n), GROUP, 0, stream>>>(params_, q, n, d, table_.data, grid_.data);
                nodes_batch<<<nodes, GROUP, 0, stream>>>(params_, grid_.data, active_.data, d);
                gather_batch<<<groups(n), GROUP, 0, stream>>>(params_, q, n, d, table_.data, grid_.data);
            };
            if (graph_) {
                while (size >= 16) {
                    multi_.run(16, submit);
                    size -= 16;
                }
                while (size-- > 0)
                    single_.run(1, submit);
            } else
                for (int j = 0; j < size; ++j)
                    submit(nullptr);
            check(cudaGetLastError(), "snow batch");
            check(cudaMemcpy(&b, d, sizeof(b), cudaMemcpyDeviceToHost), "finish batch");
            if (b.steps <= 0 || b.t <= time)
                throw std::runtime_error("invalid batch CFL");
            rate_ = b.steps / (b.t - time);
            blocks_ = b.blocks;
            steps += b.steps;
            since_sort_ += b.steps;
            time = b.t;
        }
        return steps;
    }
    void upload(const Particles &q) override {
        if (q.size() > (size_t)INT_MAX)
            throw std::invalid_argument("too many particles");
        invalidate();
        batches_ = 0;
        rate_ = 5200;
        if (batch_)
            batch_state_.resize(1);
        if (reuse_) {
            table_.fill_bytes(0xff);
            blocks_ = 0;
            stats_.resize(1);
            stats_.fill_bytes(0);
            previous_.resize(q.size());
            previous_.fill_bytes(0xff);
            refs_.resize(table_.count);
            refs_.fill_bytes(0);
            marked_.resize(table_.count);
            marked_.fill_bytes(0);
            dirty_.resize(1);
            dirty_.fill_bytes(0);
            list_.resize(table_.count);
        }
        scale_.resize(0);
        x_.put(q.x); v_.put(q.v); C_.put(q.C); F_.put(q.F); state_.put(q.state);
        material_.put(q.material);
        const long long n = (long long)q.size();
        id_.resize(q.size());
        order_.resize(q.size());
        scratch_.resize(q.size());
        if (n) identity_kernel<<<groups(n), GROUP>>>(id_.data, n);
        check(cudaGetLastError(), "upload");
        since_sort_ = INT_MAX;
    }
    // Restores the order the particles were uploaded in.
    void download(Particles& q) override {
        std::vector<int> id;
        id_.get(id);
        fetch(x_, id, q.x); fetch(v_, id, q.v); fetch(C_, id, q.C); fetch(F_, id, q.F);
        fetch(state_, id, q.state); fetch(material_, id, q.material);
    }
    void set_colliders(std::vector<Collider> c) override {
        invalidate();
        Solver::set_colliders(std::move(c));
        for (size_t i = 0; i < colliders_.size(); ++i) phi_[i].put(colliders_[i].phi);
    }
    void set_bodies(std::vector<RigidBody> b) override {
        Solver::set_bodies(std::move(b));
        for (size_t i = 0; i < bodies_.size(); ++i) body_phi_[i].put(bodies_[i].shape.phi);
    }
    void set_coupling(const std::vector<Vec3>& push, const std::vector<float>& damp) override {
        invalidate();
        push_.put(push);
        damp_.put(damp);
    }
    void exchange(const std::vector<float>& scale, const std::vector<Vec3>& v) override {
        validate_exchange(x_.count, scale, v);
        if (scale_.count != scale.size())
            invalidate();
        scale_.put(scale);
        incoming_.put(v);
        if (!v.empty()) update_velocity<<<groups(v.size()), GROUP>>>(v_.data, incoming_.data, id_.data, v.size());
        check(cudaGetLastError(), "exchange velocity");
    }
    float max_signal() override {
        const long long n = (long long)x_.count;
        if (!n) return 0;
        counter_.fill_bytes(0);
        signal_kernel<<<groups(n), GROUP>>>(params_, view(), n, counter_.data, fast_);
        check(cudaGetLastError(), "signal kernel");
        float s = 0;
        check(cudaMemcpy(&s, counter_.data, sizeof s, cudaMemcpyDeviceToHost), "speed");
        return s;
    }
    void step(double time, float dt) override {
        const long long n = (long long)x_.count;
        if (!n) return;  // bodies only move together with particles here
        activate(n);
        if (since_sort_ >= (fast_ ? 512 : SORT_EVERY)) {
            sort(n);
            since_sort_ = 0;
        }
        ++since_sort_;
        ColliderSet set = collider_views(time, dt);
        for (int i = 0; i < set.count; ++i)
            set.item[i].phi = set.item[i].body < 0 ? phi_[i].data : body_phi_[set.item[i].body].data;
        const ParticleView q = view();
        const long long nodes = (long long)blocks_ * BLOCK_NODES;
        check(cudaMemset(grid_.data, 0, (size_t)nodes * sizeof(Node)), "clear grid");
        p2g_kernel<<<groups(n), GROUP>>>(params_, q, n, dt, table_.data, grid_.data);
        if (!bodies_.empty()) {
            sums_.fill_bytes(0);
            body_kernel<<<groups(nodes), GROUP>>>(params_, grid_.data, active_.data, nodes, dt, set, sums_.data);
            check(cudaGetLastError(), "body kernel");
            const std::vector<double> sums = read_sums();
            for (int c = 0; c < set.count; ++c)
                if (set.item[c].body >= 0)
                    predict_body(bodies_[(size_t)set.item[c].body], sums.data() + c * BODY_SUMS, set.item[c]);
            sums_.fill_bytes(0);
        }
        grid_kernel<<<groups(nodes), GROUP>>>(params_, grid_.data, active_.data, nodes, dt, set, sums_.data);
        if (!bodies_.empty()) {
            check(cudaGetLastError(), "grid kernel");
            const std::vector<double> sums = read_sums();
            for (int c = 0; c < set.count; ++c) {
                const int b = set.item[c].body;
                if (b < 0) continue;
                finish_body(bodies_[(size_t)b], sums.data() + c * BODY_SUMS, params_, dt);
                const float* phi = set.item[c].phi;
                set.item[c] = body_view(bodies_[(size_t)b], {0, 0, 0}, dt);  // pose after the step
                set.item[c].phi = phi;
                set.item[c].body = b;
            }
        }
        g2p_kernel<<<groups(n), GROUP>>>(params_, q, n, dt, grid_.data, table_.data, set);
        check(cudaGetLastError(), "step");
    }

private:
    std::vector<double> read_sums() const {
        std::vector<double> s(sums_.count);
        check(cudaMemcpy(s.data(), sums_.data, s.size() * sizeof(double), cudaMemcpyDeviceToHost), "body sums");
        return s;
    }
    ParticleView view() const {
        return {x_.data, v_.data, C_.data, F_.data, state_.data, material_.data,
                push_.count == x_.count ? push_.data : nullptr, damp_.count == x_.count ? damp_.data : nullptr,
                id_.data, scale_.data};
    }
    void reserve(size_t blocks) {
        active_.resize(blocks);
        bins_.resize(blocks);
        grid_.resize(blocks * BLOCK_NODES);
    }
    void activate(long long n) {
        if (reuse_) {
            check(cudaMemcpy(counter_.data, &blocks_, sizeof(int), cudaMemcpyHostToDevice), "old blocks");
            update_blocks(int(n), counter_.data, nullptr);
            check(cudaMemcpy(&blocks_, counter_.data, sizeof(int), cudaMemcpyDeviceToHost), "new blocks");
            return;
        }
        if (blocks_) release_kernel<<<groups(blocks_), GROUP>>>(table_.data, active_.data, blocks_);
        for (;;) {
            const int capacity = (int)active_.count;
            counter_.fill_bytes(0);
            activate_kernel<<<groups(n), GROUP>>>(
                params_, x_.data, n, Activate{table_.data, active_.data, counter_.data, capacity});
            check(cudaGetLastError(), "activate");
            check(cudaMemcpy(&blocks_, counter_.data, sizeof(int), cudaMemcpyDeviceToHost), "block count");
            if (blocks_ <= capacity) return;
            // Blocks past the capacity hold -2 and are not in the list, so
            // start from an empty table.
            table_.fill_bytes(0xff);
            reserve((size_t)blocks_ + blocks_ / 2);
        }
    }
    void sort_device(int n) {
        bins_.fill_bytes(0);
        spatial_bins<<<groups(n), GROUP>>>(params_, x_.data, n, bins_.data, nullptr);
        offsets<<<1, GROUP>>>(bins_.data, int(table_.count));
        spatial_bins<<<groups(n), GROUP>>>(params_, x_.data, n, bins_.data, order_.data);
        apply_order(n);
    }
    void sort(long long n) {
        bins_.fill_bytes(0);
        histogram_kernel<<<groups(n), GROUP>>>(params_, x_.data, n, table_.data, bins_.data);
        check(cudaGetLastError(), "histogram");
        std::vector<int> bins((size_t)blocks_);
        check(cudaMemcpy(bins.data(), bins_.data, bins.size() * sizeof(int), cudaMemcpyDeviceToHost), "bins");
        // Slots are claimed in arbitrary order; lay the bins out along the
        // block coordinate so that neighboring bins are close in memory.
        std::vector<long long> active((size_t)blocks_);
        check(cudaMemcpy(active.data(), active_.data, active.size() * sizeof(long long),
                         cudaMemcpyDeviceToHost), "active blocks");
        std::vector<int> by_position((size_t)blocks_);
        for (int i = 0; i < blocks_; ++i) by_position[(size_t)i] = i;
        std::sort(by_position.begin(), by_position.end(),
                  [&](int a, int b) { return active[(size_t)a] < active[(size_t)b]; });
        int total = 0;
        for (int s : by_position) {
            const int count = bins[(size_t)s];
            bins[(size_t)s] = total;
            total += count;
        }
        check(cudaMemcpy(bins_.data, bins.data(), bins.size() * sizeof(int), cudaMemcpyHostToDevice), "offsets");
        order_kernel<<<groups(n), GROUP>>>(params_, x_.data, n, table_.data, bins_.data, order_.data);
        apply_order(n);
    }
    void apply_order(long long n) {
        reorder(x_, n); reorder(v_, n); reorder(C_, n); reorder(F_, n); reorder(state_, n);
        reorder(material_, n); reorder(id_, n);
        check(cudaGetLastError(), "sort");
    }
    template <class T>
    void reorder(Buffer<T>& b, long long n) {
        static_assert(sizeof(T) <= sizeof(Mat3), "scratch is too small");
        T* tmp = reinterpret_cast<T*>(scratch_.data);
        gather_kernel<T><<<groups(n), GROUP>>>(b.data, order_.data, n, tmp);
        check(cudaMemcpy(b.data, tmp, b.count * sizeof(T), cudaMemcpyDeviceToDevice), "reorder");
    }
    template <class T>
    static void fetch(const Buffer<T>& b, const std::vector<int>& id, std::vector<T>& out) {
        std::vector<T> raw;
        b.get(raw);
        out.resize(raw.size());
        for (size_t i = 0; i < raw.size(); ++i) out[(size_t)id[i]] = raw[i];
    }

    bool batch_ = false, reuse_ = false;
    double rate_ = 5200;
    long long batches_ = 0;
    Buffer<ScheduleStats> stats_;
    Buffer<Batch> batch_state_;
    Buffer<int3> previous_;
    Buffer<int> refs_, marked_, dirty_, list_;
    int blocks_ = 0; // active blocks
    int since_sort_ = SORT_EVERY;
    Buffer<Vec3> x_, v_;
    Buffer<Mat3> C_, F_, scratch_;
    Buffer<Vec3> push_, incoming_;
    Buffer<float> state_, damp_, scale_;
    Buffer<int> id_, material_, order_, table_, bins_, counter_;
    Buffer<long long> active_;
    Buffer<Node> grid_;
    Buffer<float> phi_[MAX_COLLIDERS], body_phi_[MAX_COLLIDERS];
    Buffer<double> sums_;
};

}  // namespace

std::unique_ptr<Solver> make_cuda_solver(const Params& p) {
    return std::unique_ptr<Solver>(new CudaSolver(p));
}

}  // namespace mpm
