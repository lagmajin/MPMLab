// Snow powder and sand dust: passive specks that impacts throw off the
// surface. They carry no mass back into the solver and exist only to be drawn.
#pragma once
#include <random>
#include <vector>

#include "mpmlab/render_kernels.h"
#include "mpmlab/solver.h"

namespace mpm {

struct DustLook {
    float amount;    // 0 turns dust off; scales the optical area thrown up
    float tear;      // how much tearing adds to what impacts throw up
    float drag;      // time to take on the speed of the air, s
    float settle;    // fall speed in still air, m/s
    float life;      // s until a speck has thinned out
    Vec3 albedo;
};

class Dust {
public:
    Dust(const DustLook& look, unsigned seed) : look_(look), random_(seed) {}
    // Call after every frame of `dt` simulated seconds.
    void update(const Params&, const Particles&, double time, float dt, Vec3 ball, float ball_radius);
    const std::vector<HazePoint>& points() const { return points_; }

private:
    struct Speck { Vec3 x, v; float age, area; };
    DustLook look_;
    std::mt19937 random_;
    std::vector<Vec3> before_;  // particle velocities of the last frame
    std::vector<Speck> specks_;
    std::vector<HazePoint> points_;
};

}  // namespace mpm
