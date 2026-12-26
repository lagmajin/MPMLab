#pragma once
#include <memory>
#include <string>
#include <vector>

#include "mpmlab/body.h"
#include "mpmlab/kernels.h"
#include "mpmlab/mesh.h"

namespace mpm {

struct Particles {
    std::vector<Vec3> x, v;
    std::vector<Mat3> C, F;
    std::vector<float> state;
    std::vector<int> material;
    void add(Vec3 position, Vec3 velocity, int material_index = 0);
    size_t size() const { return x.size(); }
    ParticleView view() { return {x.data(), v.data(), C.data(), F.data(), state.data(), material.data(), nullptr, nullptr, nullptr}; }
};

struct State {
    Params params{};
    Particles particles;
    double time = 0;
    int frame = 0;
};

// 8 particles fill one cell. Particles pick a material by its index here.
Params make_params(Vec3 size, float dx, const std::vector<Material>& materials);
inline Params make_params(Vec3 size, float dx, Material m) {
    return make_params(size, dx, std::vector<Material>{m});
}

class Solver {
public:
    virtual ~Solver() = default;
    virtual void upload(const Particles&) = 0;
    virtual void download(Particles&) = 0;
    // Absolute values in upload order. Scale persists until next upload, outside checkpoints.
    virtual void exchange(const std::vector<float>& scale, const std::vector<Vec3>& velocity) = 0;
    // Experimental CUDA scheduling for small domains, select before upload.
    struct ScheduleStats { long long batches=0, active_sum=0, inserted=0, removed=0; };
    virtual ScheduleStats schedule_stats() const { return {}; }
    virtual void snow_pipeline(bool graph, bool device_sort);
    // Experimental borrowed CUDA pointers. Reacquire after advancing or changing buffers.
    virtual ParticleView snow_device_view(float*& scales);
    virtual void snow_schedule(bool batch, bool reuse);
    void snow_fast_path(bool on) { fast_ = on; }
    virtual float max_signal() = 0;  // largest signal_speed()
    // One step from `time`; advance() picks a stable dt.
    virtual void step(double time, float dt) = 0;
    // Outside influence per particle, in upload order, until the next call:
    // acceleration and dampness. Empty vectors switch them off.
    virtual void set_coupling(const std::vector<Vec3>& push, const std::vector<float>& damp) = 0;
    // Kinematic colliders and rigid bodies share MAX_COLLIDERS slots.
    virtual void set_colliders(std::vector<Collider> c);
    virtual void set_bodies(std::vector<RigidBody> b);
    // The bodies as the last step left them, in host memory.
    const std::vector<RigidBody>& bodies() const { return bodies_; }
    // Advances from `time` by `seconds` with CFL-limited steps. Returns the count.
    virtual int advance(double time, double seconds);

protected:
    explicit Solver(const Params& p) : params_(p) {}
    ColliderSet collider_views(double time, double dt) const;
    bool fast_ = false;
    static void validate_exchange(size_t n, const std::vector<float>& scale, const std::vector<Vec3>& velocity);
    Params params_;
    std::vector<Collider> colliders_;
    std::vector<RigidBody> bodies_;
};

// Dense by default. The sparse layout matches the CUDA backend.
std::unique_ptr<Solver> make_cpu_solver(const Params&, bool sparse = false);
std::unique_ptr<Solver> make_cuda_solver(const Params&);  // throws if built without CUDA

// Checkpoints hold the full state. Files use the native little-endian layout.
void save_checkpoint(const std::string& path, const State&);
State load_checkpoint(const std::string& path);
// OpenVDB grids sampled at the simulation dx: `v` (m/s) and, for each material
// present, `density_<index>`, plus their sum `density`. 1 means rest density.
// Throws if the library was built without OpenVDB.
void save_vdb(const std::string& path, const Params&, const Particles&);
// Binary PLY with position, velocity and material index.
void save_ply(const std::string& path, const Particles&);

// A block with its corner at `corner`, 8 jittered particles per cell.
void fill_box(Particles&, const Params&, Vec3 corner, Vec3 extent, unsigned seed, int material = 0);

}  // namespace mpm
