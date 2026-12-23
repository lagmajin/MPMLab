// Dry sand: Hencky elasticity with a Drucker-Prager yield surface
// (Klar et al. 2016) and volume correction (Tampubolon et al. 2017).
#pragma once
#include "mpmlab/math.h"

namespace mpm {

struct SandParams {
    float mu, lambda;  // Lame parameters, Pa
    float alpha;       // Drucker-Prager friction slope
};

MPM_HD SandParams make_sand(float young, float poisson, float friction_deg) {
    const float s = sinf(friction_deg * 3.14159265f / 180.0f);
    return {young / (2.0f * (1.0f + poisson)),
            young * poisson / ((1.0f + poisson) * (1.0f - 2.0f * poisson)),
            sqrtf(2.0f / 3.0f) * 2.0f * s / (3.0f - s)};
}

// Projects principal log strains onto the yield surface. `volume` stores the
// expansion that happened while the sand was stress-free, so the material has
// to be compressed by the same amount before it carries load again.
MPM_HD void project_sand(const SandParams& p, float e[3], float& volume) {
    for (int i = 0; i < 3; ++i) e[i] += volume / 3.0f;
    const float tr = e[0] + e[1] + e[2];
    if (tr >= 0) {  // separated grains: no stress
        volume = tr;
        e[0] = e[1] = e[2] = 0;
        return;
    }
    volume = 0;
    float d[3];
    for (int i = 0; i < 3; ++i) d[i] = e[i] - tr / 3.0f;
    const float n = sqrtf(d[0] * d[0] + d[1] * d[1] + d[2] * d[2]);
    const float limit = -p.alpha * tr * (3.0f * p.lambda + 2.0f * p.mu) / (2.0f * p.mu);
    if (n > limit)
        for (int i = 0; i < 3; ++i) e[i] = tr / 3.0f + d[i] * (limit / n);
}

// Replaces trial F by its plastic projection and returns Kirchhoff stress.
MPM_HD Mat3 update_sand(const SandParams& p, Mat3& F, float& volume) {
    Mat3 U, V;
    float s[3], e[3], tau[3];
    svd3(F, U, s, V);
    for (int i = 0; i < 3; ++i) e[i] = logf(fmaxf(s[i], 1e-4f));
    project_sand(p, e, volume);
    const float tr = e[0] + e[1] + e[2];
    for (int i = 0; i < 3; ++i) {
        s[i] = expf(e[i]);
        tau[i] = 2.0f * p.mu * e[i] + p.lambda * tr;
    }
    F = mul_diag_t(U, s, V);
    return mul_diag_t(U, tau, U);
}

}  // namespace mpm
