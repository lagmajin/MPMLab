#pragma once
#include "mpmlab/math.h"
namespace mpm {
// Subgrid veneer, per unit horizontal area. SI. These rates are hypotheses.
struct Skin {
    float peak = 0, bond = 1, loose = 0, missing = 0;
    MPM_HD float fracture(float rate, float compaction, float dt) {
        peak = fmaxf(peak, compaction);
        float lost = bond * (1 - expf(-dt * fmaxf(0, rate - 8 * (1 + peak))));
        bond -= lost;
        // Remaining mass in a 0.2 mm surface layer at 150 kg/m3.
        loose += .03f * lost;
        return lost;
    }
    MPM_HD void heal(float dt, bool history) {
        float share = 1 - expf(-dt * (history ? 1 + 5 * peak : 1) / .35f);
        float mass = share * loose;

        loose -= mass;
        bond += mass / .03f;
    }
};
// Constant wind Stokes response. Eight equal shares at the corners are output only.
MPM_HD float stokes_spread(float age, float diameter, float foot_gap, float bed_gap) {
    float tau = 917 * diameter * diameter / (18 * 1.8e-5f);
    float sigma = .28f * (age + tau * expm1f(-age / tau));
    float limit = fminf(age * 1.5f, .8f * fmaxf(0, fminf(foot_gap, bed_gap)));
    return fminf(fmaxf(0, sigma), limit / sqrtf(3.f));
}
struct Flake {
    Vec3 x, v, wind;
    MPM_HD void step(float dt, float d, Vec3 noise, bool drag, float rms) {
        // OU velocity starting at rest, 25 ms correlation. Frozen slip over the drag substep.
        float a = expf(-dt / .025f);
        wind = wind * a + noise * (rms * sqrtf(1 - a * a));
        Vec3 slip = wind - v;
        float re = 1.2f * d * length(slip) / 1.8e-5f;
        float beta = 18 * 1.8e-5f / (917 * d * d) * (1 + .15f * powf(re, .687f));
        if (drag)
            v = v + slip * (1 - expf(-dt * beta));
        v.y -= 9.81f * dt;
        x = x + v * dt;
    }
};
} // namespace mpm
