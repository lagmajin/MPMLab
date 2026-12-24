// FLIP water that trades momentum with an MPM sand solver.
//
// The particle and face transfers, the packing correction, the 96/4 FLIP/PIC
// blend and the air tracer follow liquid/breaker.cpp of ShaderLabLiquid
// (lagmajin), with run-time sizes and a red-black pressure sweep.
#pragma once
#include <random>
#include <vector>

#include "mpmlab/solver.h"

namespace mpm {

struct WaterParticle { Vec3 x, v; float air; };  // air: 0 clear, 1 white

// Whitewater: massless tracers that the water throws off (docs/theory/05).
enum FoamKind { SPRAY = 0, FOAM = 1, BUBBLE = 2 };
struct FoamParticle { Vec3 x, v; float life; int kind; };

class Water {
public:
    // A box of `size` meters with cells of `h`. With `open_end` water leaves
    // through the wall at x = size.x.
    Water(Vec3 size, float h, bool open_end);

    void fill_box(Vec3 corner, Vec3 extent, Vec3 velocity, unsigned seed);
    // Advances by dt and exchanges drag with the sand. push[i] receives the
    // acceleration of sand particle i, to be applied while the sand advances by
    // the same dt; immersed[i] tells how full of water its surroundings are.
    void step(float dt, const Params& sand, const Particles& grains, std::vector<Vec3>& push,
              std::vector<float>& immersed);

    float max_speed() const;
    float spacing() const { return h_; }
    float particle_mass() const { return 1000 * h_ * h_ * h_ / 8; }
    const std::vector<WaterParticle>& particles() const { return drops_; }
    const std::vector<FoamParticle>& foam() const { return foam_; }
    // Pressure of the last step at x, Pa. Zero in air.
    float pressure(Vec3 x) const;

    Vec3 gravity = {0, -9.81f, 0};
    float drag = 250;        // 1/s where sand fills a cell
    float foam_rate = 60;    // tracers per second from a fully aerated particle
    size_t foam_limit = 200000;
    int iterations = 40;     // pressure sweeps

private:
    struct Cell { float u[3], mass[3], before[3], sand[3], push[3]; float density, solid, dp, p; bool wet; };
    // Calls fn(cell, weight) for the 8 samples around x. axis -1 is the cell
    // center, 0..2 the lower face along that axis.
    template <class Fn> void around(Vec3 x, int axis, Fn fn) const;
    int cell_of(Vec3 x) const;
    void project(float dt);
    void update_foam(float dt);
    float random() { return (float)(rng_() >> 8) / 16777216.0f; }

    Vec3 size_;
    float h_;
    bool open_;
    int n_[3], stride_[3];
    std::vector<Cell> grid_;
    std::vector<WaterParticle> drops_;
    std::vector<FoamParticle> foam_;
    std::mt19937 rng_{97};
    std::vector<int> wet_[2];  // by checkerboard color
};

}  // namespace mpm
