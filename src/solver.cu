// Dense-grid CUDA backend. It runs the same kernels as the CPU reference.
#include <cuda_runtime.h>

#include <stdexcept>
#include <string>

#include "mpmlab/solver.h"

namespace mpm {
namespace {

void check(cudaError_t e, const char* what) {
    if (e != cudaSuccess)
        throw std::runtime_error(std::string(what) + ": " + cudaGetErrorString(e));
}

template <class T>
struct Buffer {
    T* data = nullptr;
    size_t count = 0;
    Buffer() = default;
    Buffer(const Buffer&) = delete;
    Buffer& operator=(const Buffer&) = delete;
    ~Buffer() { cudaFree(data); }
    void resize(size_t n) {
        if (n == count) return;
        cudaFree(data);
        data = nullptr;
        count = 0;
        if (n) check(cudaMalloc(&data, n * sizeof(T)), "GPU allocation");
        count = n;
    }
    void put(const std::vector<T>& v) {
        resize(v.size());
        if (count) check(cudaMemcpy(data, v.data(), count * sizeof(T), cudaMemcpyHostToDevice), "upload");
    }
    void get(std::vector<T>& v) const {
        v.resize(count);
        if (count) check(cudaMemcpy(v.data(), data, count * sizeof(T), cudaMemcpyDeviceToHost), "download");
    }
};

struct AtomicAdd {
    Node* grid;
    __host__ __device__ void operator()(long long k, Node a) const {
#ifdef __CUDA_ARCH__
        atomicAdd(&grid[k].px, a.px);
        atomicAdd(&grid[k].py, a.py);
        atomicAdd(&grid[k].pz, a.pz);
        atomicAdd(&grid[k].m, a.m);
#else
        (void)k; (void)a;
#endif
    }
};

__global__ void p2g_kernel(Params p, ParticleView q, long long n, float dt, Node* grid) {
    const long long i = blockIdx.x * (long long)blockDim.x + threadIdx.x;
    if (i < n) p2g(p, q, i, dt, AtomicAdd{grid});
}

__global__ void grid_kernel(Params p, Node* grid, long long n, float dt) {
    const long long c = blockIdx.x * (long long)blockDim.x + threadIdx.x;
    if (c >= n) return;
    const int i = (int)(c % p.nx);
    const int j = (int)(c / p.nx % p.ny);
    const int k = (int)(c / ((long long)p.nx * p.ny));
    grid_node(p, grid[c], i, j, k, dt);
}

__global__ void g2p_kernel(Params p, ParticleView q, long long n, float dt, const Node* grid) {
    const long long i = blockIdx.x * (long long)blockDim.x + threadIdx.x;
    if (i < n) g2p(p, q, i, dt, grid);
}

// Non-negative floats order the same as their bits, and NaN or infinity sorts
// above every finite value once the sign bit is cleared.
__global__ void speed_kernel(const Vec3* v, long long n, int* best) {
    const long long i = blockIdx.x * (long long)blockDim.x + threadIdx.x;
    if (i < n) atomicMax(best, __float_as_int(dot(v[i], v[i])) & 0x7fffffff);
}

constexpr int BLOCK = 256;
int blocks(long long n) { return (int)((n + BLOCK - 1) / BLOCK); }

class CudaSolver final : public Solver {
public:
    explicit CudaSolver(const Params& p) : Solver(p) {
        nodes_ = (long long)p.nx * p.ny * p.nz;
        grid_.resize((size_t)nodes_);
        best_.resize(1);
    }
    void upload(const Particles& q) override {
        x_.put(q.x); v_.put(q.v); C_.put(q.C); F_.put(q.F); volume_.put(q.volume);
    }
    void download(Particles& q) override {
        x_.get(q.x); v_.get(q.v); C_.get(q.C); F_.get(q.F); volume_.get(q.volume);
    }
    float max_speed() override {
        if (!x_.count) return 0;
        check(cudaMemset(best_.data, 0, sizeof(int)), "clear");
        speed_kernel<<<blocks((long long)x_.count), BLOCK>>>(v_.data, (long long)x_.count, best_.data);
        check(cudaGetLastError(), "speed kernel");
        float s = 0;
        check(cudaMemcpy(&s, best_.data, sizeof s, cudaMemcpyDeviceToHost), "speed");
        return sqrtf(s);
    }
    void step(float dt) override {
        const long long n = (long long)x_.count;
        if (!n) return;
        const ParticleView q{x_.data, v_.data, C_.data, F_.data, volume_.data};
        check(cudaMemset(grid_.data, 0, (size_t)nodes_ * sizeof(Node)), "clear");
        p2g_kernel<<<blocks(n), BLOCK>>>(params_, q, n, dt, grid_.data);
        grid_kernel<<<blocks(nodes_), BLOCK>>>(params_, grid_.data, nodes_, dt);
        g2p_kernel<<<blocks(n), BLOCK>>>(params_, q, n, dt, grid_.data);
        check(cudaGetLastError(), "step");
    }

private:
    long long nodes_ = 0;
    Buffer<Vec3> x_, v_;
    Buffer<Mat3> C_, F_;
    Buffer<float> volume_;
    Buffer<Node> grid_;
    Buffer<int> best_;
};

}  // namespace

std::unique_ptr<Solver> make_cuda_solver(const Params& p) {
    return std::unique_ptr<Solver>(new CudaSolver(p));
}

}  // namespace mpm
