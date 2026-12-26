#include "mpmlab/solver.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <random>
#include <stdexcept>

namespace mpm {

void Solver::validate_exchange(size_t n, const std::vector<float>& scale, const std::vector<Vec3>& velocity) {
    if (scale.size() != n || velocity.size() != n) throw std::invalid_argument("exchange size");
    for (size_t i = 0; i < n; ++i)
        if (!(scale[i] > 0) || !std::isfinite(scale[i]) || !std::isfinite(dot(velocity[i], velocity[i])))
            throw std::invalid_argument("exchange state");
}

void Particles::add(Vec3 position, Vec3 velocity, int material_index) {
    x.push_back(position);
    v.push_back(velocity);
    C.push_back(zero3());
    F.push_back(identity3());
    state.push_back(0);
    material.push_back(material_index);
}

Params make_params(Vec3 size, float dx, const std::vector<Material>& materials) {
    if (materials.empty() || materials.size() > MAX_MATERIALS)
        throw std::invalid_argument("1 to 4 materials are supported");
    if (!(dx > 0) || !(size.x > 0) || !(size.y > 0) || !(size.z > 0))
        throw std::invalid_argument("dx and box size must be positive");
    Params p{};
    auto cells = [dx](float s) { return std::max(1, (int)std::lround(s / dx)); };
    const int c[3] = {cells(size.x), cells(size.y), cells(size.z)};
    p.nx = c[0] + 1 + 2 * PAD;
    p.ny = c[1] + 1 + 2 * PAD;
    p.nz = c[2] + 1 + 2 * PAD;
    p.dx = dx;
    p.size = {c[0] * dx, c[1] * dx, c[2] * dx};
    p.gravity = {0, -9.81f, 0};
    p.volume = dx * dx * dx / 8.0f;
    p.wall_friction = 0.6f;
    p.walls = 1;
    for (const Material& m : materials) p.materials[p.material_count++] = m;
    return p;
}

void Solver::set_colliders(std::vector<Collider> c) {
    if (c.size() + bodies_.size() > MAX_COLLIDERS) throw std::invalid_argument("too many colliders");
    colliders_ = std::move(c);
}

void Solver::set_bodies(std::vector<RigidBody> b) {
    if (b.size() + colliders_.size() > MAX_COLLIDERS) throw std::invalid_argument("too many colliders");
    bodies_ = std::move(b);
}

ColliderSet Solver::collider_views(double time, double dt) const {
    ColliderSet s{};
    for (const Collider& c : colliders_) s.item[s.count++] = c.view(time, dt);
    for (size_t b = 0; b < bodies_.size(); ++b) {
        s.item[s.count] = body_view(bodies_[b], params_.gravity, (float)dt);
        s.item[s.count++].body = (int)b;
    }
    return s;
}

void Solver::snow_pipeline(bool graph, bool device_sort) {
    if (graph || device_sort)
        throw std::invalid_argument("requires CUDA");
}
ParticleView Solver::snow_device_view(float*&) { throw std::invalid_argument("requires CUDA"); }

void Solver::snow_schedule(bool batch, bool reuse) {
    if (batch || reuse) throw std::invalid_argument("requires CUDA");
}

int Solver::advance(double time, double seconds) {
    const double end = time + seconds;
    int steps = 0;
    while (end - time > 1e-9) {
        float speed = max_signal();
        if (!std::isfinite(speed)) throw std::runtime_error("simulation diverged");
        if (speed <= 0 && bodies_.empty()) return steps;  // nothing moves
        speed = std::max(speed, 1e-3f);
        // A collider may not cross 0.4 of a cell either; look one long step ahead.
        const double probe = std::min(end - time, 0.4 * params_.dx / speed);
        const float grains = speed;
        for (const Collider& c : colliders_) {
            const ColliderView w = c.view(time, probe);
            speed = std::max(speed, grains + length(w.v) + length(w.omega) * c.radius);
        }
        for (const RigidBody& b : bodies_) {
            const Vec3 v = b.v + params_.gravity * (float)probe;
            speed = std::max(speed, grains + length(v) + length(b.omega()) * b.shape.radius);
        }
        // 0.4 of a cell per step for the material wave and the motion together.
        const double limit = 0.4 * params_.dx / speed;
        const double dt = (end - time) / std::ceil((end - time) / limit);
        step(time, (float)dt);
        time += dt;
        ++steps;
    }
    return steps;
}

namespace {

class CpuSolver final : public Solver {
public:
    CpuSolver(const Params& p, bool sparse) : Solver(p) {
        if (sparse) table_.assign((size_t)table_size(p), -1);
        else grid_.resize((size_t)p.nx * p.ny * p.nz);
    }
    void upload(const Particles& q) override { q_ = q; scale_.clear(); }
    void exchange(const std::vector<float>& scale, const std::vector<Vec3>& v) override {
        validate_exchange(q_.size(), scale, v);
        scale_ = scale;
        q_.v = v;
    }
    void download(Particles& q) override { q = q_; }
    void set_coupling(const std::vector<Vec3>& push, const std::vector<float>& damp) override {
        push_ = push;
        damp_ = damp;
    }
    float max_signal() override {
        float s = 0;
        const ParticleView q = q_.view();
        for (long long i = 0; i < (long long)q_.size(); ++i) {
            const float c = signal_speed(params_, q, i);
            if (c != c) return c;  // NaN
            s = std::max(s, c);
        }
        return s;
    }
    void step(double time, float dt) override {
        ParticleView q = q_.view();
        const long long n = (long long)q_.size();
        if (!scale_.empty()) q.volume_scale = scale_.data();
        if (push_.size() == q_.size()) q.push = push_.data();
        if (damp_.size() == q_.size()) q.damp = damp_.data();
        ColliderSet set = collider_views(time, dt);
        const int* table = table_.empty() ? nullptr : table_.data();
        if (table) {
            for (long long b : active_) table_[(size_t)b] = -1;
            active_.clear();
            for (long long i = 0; i < n; ++i)
                for_blocks(params_, make_stencil(params_, q.x[i]), [this](int, long long b) {
                    if (table_[(size_t)b] >= 0) return;
                    table_[(size_t)b] = (int)active_.size();
                    active_.push_back(b);
                });
            grid_.resize(active_.size() * BLOCK_NODES);
        }
        std::fill(grid_.begin(), grid_.end(), Node{0, 0, 0, 0});
        Node* grid = grid_.data();
        for (long long i = 0; i < n; ++i)
            p2g(params_, q, i, dt, table, [grid](long long k, Node a) {
                Node& g = grid[k];
                g.px += a.px; g.py += a.py; g.pz += a.pz; g.m += a.m;
            });
        // Calls fn(node, i, j, k) for every node in use.
        auto for_nodes = [&](auto fn) {
            if (table) {
                for (size_t s = 0; s < active_.size(); ++s)
                    for (int m = 0; m < BLOCK_NODES; ++m) {
                        int i, j, k;
                        sparse_coords(params_, active_[s], m, i, j, k);
                        fn(grid[s * BLOCK_NODES + m], i, j, k);
                    }
            } else {
                for (int k = 0; k < params_.nz; ++k)
                    for (int j = 0; j < params_.ny; ++j)
                        for (int i = 0; i < params_.nx; ++i)
                            fn(grid[node_index(params_, i, j, k)], i, j, k);
            }
        };
        double sums[MAX_COLLIDERS * BODY_SUMS] = {};
        auto add = [&sums](int slot, double value) { sums[slot] += value; };
        if (!bodies_.empty()) {
            for_nodes([&](const Node& g, int i, int j, int k) { body_node(params_, g, i, j, k, dt, set, add); });
            for (int c = 0; c < set.count; ++c)
                if (set.item[c].body >= 0)
                    predict_body(bodies_[(size_t)set.item[c].body], sums + c * BODY_SUMS, set.item[c]);
        }
        for_nodes([&](Node& g, int i, int j, int k) { grid_node(params_, g, i, j, k, dt, set, add); });
        for (int c = 0; c < set.count; ++c) {
            const int b = set.item[c].body;
            if (b < 0) continue;
            finish_body(bodies_[(size_t)b], sums + c * BODY_SUMS, params_, dt);
            const float* phi = set.item[c].phi;
            set.item[c] = body_view(bodies_[(size_t)b], {0, 0, 0}, dt);  // pose after the step, for g2p
            set.item[c].phi = phi;
            set.item[c].body = b;
        }
        for (long long i = 0; i < n; ++i) g2p(params_, q, i, dt, grid, table, set);
    }

private:
    Particles q_;
    std::vector<Node> grid_;
    std::vector<Vec3> push_;
    std::vector<float> damp_, scale_;
    std::vector<int> table_;        // empty when dense
    std::vector<long long> active_;
};

struct File {
    std::FILE* f;
    File(const std::string& path, const char* mode) : f(std::fopen(path.c_str(), mode)) {
        if (!f) throw std::runtime_error("cannot open " + path);
    }
    ~File() { if (f) std::fclose(f); }
    void write(const void* p, size_t bytes) {
        if (bytes && std::fwrite(p, 1, bytes, f) != bytes) throw std::runtime_error("write failed");
    }
    void read(void* p, size_t bytes) {
        if (bytes && std::fread(p, 1, bytes, f) != bytes)
            throw std::runtime_error("truncated checkpoint");
    }
    void close() {
        std::FILE* g = f;
        f = nullptr;
        if (std::fclose(g)) throw std::runtime_error("write failed");
    }
};

constexpr char MAGIC[8] = {'M', 'P', 'M', 'L', 'A', 'B', '0', '3'};

}  // namespace

std::unique_ptr<Solver> make_cpu_solver(const Params& p, bool sparse) {
    return std::make_unique<CpuSolver>(p, sparse);
}

#ifndef MPMLAB_CUDA
std::unique_ptr<Solver> make_cuda_solver(const Params&) {
    throw std::runtime_error("this build has no CUDA backend");
}
#endif

void save_checkpoint(const std::string& path, const State& s) {
    File f(path, "wb");
    const Particles& q = s.particles;
    const uint64_t n = q.size();
    const uint32_t param_bytes = sizeof(Params);
    f.write(MAGIC, 8);
    f.write(&param_bytes, 4);
    f.write(&s.params, sizeof(Params));
    f.write(&s.time, 8);
    f.write(&s.frame, 4);
    f.write(&n, 8);
    f.write(q.x.data(), n * sizeof(Vec3));
    f.write(q.v.data(), n * sizeof(Vec3));
    f.write(q.C.data(), n * sizeof(Mat3));
    f.write(q.F.data(), n * sizeof(Mat3));
    f.write(q.state.data(), n * sizeof(float));
    f.write(q.material.data(), n * sizeof(int));
    f.close();
}

State load_checkpoint(const std::string& path) {
    File f(path, "rb");
    char magic[8];
    uint32_t param_bytes = 0;
    f.read(magic, 8);
    f.read(&param_bytes, 4);
    if (std::memcmp(magic, MAGIC, 8) || param_bytes != sizeof(Params))
        throw std::runtime_error("not a checkpoint of this version: " + path);
    State s;
    uint64_t n = 0;
    f.read(&s.params, sizeof(Params));
    f.read(&s.time, 8);
    f.read(&s.frame, 4);
    f.read(&n, 8);
    if (n > (1ull << 32)) throw std::runtime_error("corrupt checkpoint");
    Particles& q = s.particles;
    q.x.resize(n); f.read(q.x.data(), n * sizeof(Vec3));
    q.v.resize(n); f.read(q.v.data(), n * sizeof(Vec3));
    q.C.resize(n); f.read(q.C.data(), n * sizeof(Mat3));
    q.F.resize(n); f.read(q.F.data(), n * sizeof(Mat3));
    q.state.resize(n); f.read(q.state.data(), n * sizeof(float));
    q.material.resize(n); f.read(q.material.data(), n * sizeof(int));
    if (s.params.material_count < 1 || s.params.material_count > MAX_MATERIALS)
        throw std::runtime_error("corrupt checkpoint");
    for (int m : q.material)
        if (m < 0 || m >= s.params.material_count) throw std::runtime_error("corrupt checkpoint");
    return s;
}

void save_ply(const std::string& path, const Particles& q) {
    File f(path, "wb");
    char head[320];
    const int len = std::snprintf(head, sizeof head,
        "ply\nformat binary_little_endian 1.0\nelement vertex %llu\n"
        "property float x\nproperty float y\nproperty float z\n"
        "property float vx\nproperty float vy\nproperty float vz\nproperty int material\nend_header\n",
        (unsigned long long)q.size());
    f.write(head, (size_t)len);
    struct Row { Vec3 x, v; int material; };
    static_assert(sizeof(Row) == 28, "PLY rows must be packed");
    std::vector<Row> rows(q.size());
    for (size_t i = 0; i < q.size(); ++i) rows[i] = {q.x[i], q.v[i], q.material[i]};
    f.write(rows.data(), rows.size() * sizeof(Row));
    f.close();
}

void fill_box(Particles& q, const Params& p, Vec3 corner, Vec3 extent, unsigned seed, int material) {
    std::mt19937 rng(seed);
    const float h = p.dx * 0.5f;
    // Anywhere inside its own eighth of a cell. A tidier lattice shows up as
    // ridges once the material stretches, at any resolution.
    auto jitter = [&] { return ((float)(rng() >> 8) / 16777216.0f - 0.5f) * h; };
    const int n[3] = {(int)std::lround(extent.x / h), (int)std::lround(extent.y / h),
                      (int)std::lround(extent.z / h)};
    for (int k = 0; k < n[2]; ++k)
        for (int j = 0; j < n[1]; ++j)
            for (int i = 0; i < n[0]; ++i) {
                const float a = jitter(), b = jitter(), c = jitter();
                q.add({corner.x + (i + 0.5f) * h + a, corner.y + (j + 0.5f) * h + b,
                       corner.z + (k + 0.5f) * h + c}, {0, 0, 0}, material);
            }
}

}  // namespace mpm
