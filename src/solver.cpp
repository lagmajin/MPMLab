#include "mpmlab/solver.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <random>
#include <stdexcept>

namespace mpm {

void Particles::add(Vec3 position, Vec3 velocity) {
    x.push_back(position);
    v.push_back(velocity);
    C.push_back(zero3());
    F.push_back(identity3());
    volume.push_back(0);
}

Params make_params(Vec3 size, float dx, float density, SandParams sand) {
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
    p.mass = p.volume * density;
    p.wall_friction = 0.6f;
    p.walls = 1;
    p.sand = sand;
    return p;
}

int Solver::advance(float seconds) {
    const float density = params_.mass / params_.volume;
    const float sound = std::sqrt((params_.sand.lambda + 2 * params_.sand.mu) / density);
    double left = seconds;
    int steps = 0;
    while (left > 1e-9) {
        const float speed = max_speed();
        if (!std::isfinite(speed)) throw std::runtime_error("simulation diverged");
        // 0.4 of a cell per step for the material wave and the motion together.
        const double limit = 0.4 * params_.dx / (sound + speed);
        const double dt = left / std::ceil(left / limit);
        step((float)dt);
        left -= dt;
        ++steps;
    }
    return steps;
}

namespace {

class CpuSolver final : public Solver {
public:
    explicit CpuSolver(const Params& p)
        : Solver(p), grid_((size_t)p.nx * p.ny * p.nz) {}
    void upload(const Particles& q) override { q_ = q; }
    void download(Particles& q) override { q = q_; }
    float max_speed() override {
        float s = 0;
        for (Vec3 v : q_.v) {
            const float d = dot(v, v);
            if (!(d <= s)) s = d;  // keeps NaN
            if (d != d) return d;
        }
        return std::sqrt(s);
    }
    void step(float dt) override {
        std::fill(grid_.begin(), grid_.end(), Node{0, 0, 0, 0});
        const ParticleView q = q_.view();
        const long long n = (long long)q_.size();
        Node* grid = grid_.data();
        for (long long i = 0; i < n; ++i)
            p2g(params_, q, i, dt, [grid](long long k, Node a) {
                Node& g = grid[k];
                g.px += a.px; g.py += a.py; g.pz += a.pz; g.m += a.m;
            });
        for (int k = 0; k < params_.nz; ++k)
            for (int j = 0; j < params_.ny; ++j)
                for (int i = 0; i < params_.nx; ++i)
                    grid_node(params_, grid[node_index(params_, i, j, k)], i, j, k, dt);
        for (long long i = 0; i < n; ++i) g2p(params_, q, i, dt, grid);
    }

private:
    Particles q_;
    std::vector<Node> grid_;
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

constexpr char MAGIC[8] = {'M', 'P', 'M', 'L', 'A', 'B', '0', '1'};

}  // namespace

std::unique_ptr<Solver> make_cpu_solver(const Params& p) { return std::make_unique<CpuSolver>(p); }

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
    f.write(q.volume.data(), n * sizeof(float));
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
    q.volume.resize(n); f.read(q.volume.data(), n * sizeof(float));
    return s;
}

void save_ply(const std::string& path, const Particles& q) {
    File f(path, "wb");
    char head[256];
    const int len = std::snprintf(head, sizeof head,
        "ply\nformat binary_little_endian 1.0\nelement vertex %llu\n"
        "property float x\nproperty float y\nproperty float z\n"
        "property float vx\nproperty float vy\nproperty float vz\nend_header\n",
        (unsigned long long)q.size());
    f.write(head, (size_t)len);
    std::vector<Vec3> rows(q.size() * 2);
    for (size_t i = 0; i < q.size(); ++i) {
        rows[2 * i] = q.x[i];
        rows[2 * i + 1] = q.v[i];
    }
    f.write(rows.data(), rows.size() * sizeof(Vec3));
    f.close();
}

void fill_box(Particles& q, const Params& p, Vec3 corner, Vec3 extent, unsigned seed) {
    std::mt19937 rng(seed);
    const float h = p.dx * 0.5f;
    auto jitter = [&] { return ((float)(rng() >> 8) / 16777216.0f - 0.5f) * 0.5f * h; };
    const int n[3] = {(int)std::lround(extent.x / h), (int)std::lround(extent.y / h),
                      (int)std::lround(extent.z / h)};
    for (int k = 0; k < n[2]; ++k)
        for (int j = 0; j < n[1]; ++j)
            for (int i = 0; i < n[0]; ++i) {
                const float a = jitter(), b = jitter(), c = jitter();
                q.add({corner.x + (i + 0.5f) * h + a, corner.y + (j + 0.5f) * h + b,
                       corner.z + (k + 0.5f) * h + c}, {0, 0, 0});
            }
}

}  // namespace mpm
