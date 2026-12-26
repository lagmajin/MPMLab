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
// Stateless wind samples let a moving packet retain its history across GPU compaction.
MPM_HD float wind_uniform(unsigned i) {
    unsigned word = i * 747796405u + 2891336453u;
    word = ((word >> ((word >> 28u) + 4u)) ^ word) * 277803737u;
    return (((word >> 22u) ^ word) >> 9u) + .5f;
}
MPM_HD Vec3 wind_sample(unsigned key, unsigned frame, unsigned sub) {
    unsigned k = ((key * 83u + frame) * 64u + sub) * 4u;
    constexpr float inv = 1.f / 8388608;
    float a = sqrtf(-2 * logf(wind_uniform(k) * inv)), b = 6.2831853f * wind_uniform(k + 1) * inv;
    float c = sqrtf(-2 * logf(wind_uniform(k + 2) * inv)), d = 6.2831853f * wind_uniform(k + 3) * inv;
    return {a * cosf(b), a * sinf(b), c * cosf(d)};
}
MPM_HD Vec3 eject(Vec3 v, int ring) {
    float angle = ring * 1.57079633f + .5f;
    return v * .40f + Vec3{.28f * cosf(angle), .42f, .28f * sinf(angle)} * length(v);
}
// Mix a signed mass and impulse into a bed particle, measuring float storage error.
MPM_HD bool mix_powder(float &scale, Vec3 &v, double m0, double dm, const double *dp, double &mass_error,
                       double &momentum_error) {
    double old = scale * m0, target = old + dm;
    if (!(target > 0))
        return false;
    scale = float(target / m0);
    double actual = m0 * scale;
    if (!(actual > 0))
        return false;
    mass_error = fabs(actual - target);
    momentum_error = 0;
    auto mix = [&](float &u, double impulse) {
        double p = old * u + impulse;
        u = float(p / actual);
        momentum_error += fabs(actual * u - p);
    };
    mix(v.x, dp[0]);
    mix(v.y, dp[1]);
    mix(v.z, dp[2]);
    return true;
}
struct Flake {
    MPM_HD void contact(float gap, Vec3 normal, Vec3 velocity) {
        if (gap < 0) {
            x = x - normal * gap;
            v = v - normal * fminf(0, dot(v - velocity, normal));
        }
    }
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
