#pragma once
#include <memory>
#include <string>
#include <vector>

#include "mpmlab/kernels.h"

namespace mpm {

struct Particles {
    std::vector<Vec3> x, v;
    std::vector<Mat3> C, F;
    std::vector<float> volume;
    void add(Vec3 position, Vec3 velocity);
    size_t size() const { return x.size(); }
    ParticleView view() { return {x.data(), v.data(), C.data(), F.data(), volume.data()}; }
};

struct State {
    Params params{};
    Particles particles;
    double time = 0;
    int frame = 0;
};

// density is the bulk density in kg/m^3; 8 particles fill one cell.
Params make_params(Vec3 size, float dx, float density, SandParams sand);

class Solver {
public:
    virtual ~Solver() = default;
    virtual void upload(const Particles&) = 0;
    virtual void download(Particles&) = 0;
    virtual float max_speed() = 0;
    virtual void step(float dt) = 0;
    // Advances by `seconds` with CFL-limited steps. Returns the step count.
    int advance(float seconds);

protected:
    explicit Solver(const Params& p) : params_(p) {}
    Params params_;
};

std::unique_ptr<Solver> make_cpu_solver(const Params&);
std::unique_ptr<Solver> make_cuda_solver(const Params&);  // throws if built without CUDA

// Checkpoints hold the full state. Files use the native little-endian layout.
void save_checkpoint(const std::string& path, const State&);
State load_checkpoint(const std::string& path);
// Binary PLY with position and velocity.
void save_ply(const std::string& path, const Particles&);

// A block of sand with its corner at `corner`, 8 jittered particles per cell.
void fill_box(Particles&, const Params&, Vec3 corner, Vec3 extent, unsigned seed);

}  // namespace mpm
