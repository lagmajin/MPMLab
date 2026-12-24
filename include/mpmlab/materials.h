// Constitutive models. Each one turns the trial deformation of a step into
// Kirchhoff stress and updates the plastic state kept on the particle.
#pragma once
#include "mpmlab/math.h"

namespace mpm {

enum Model { SAND = 0, SNOW = 1, MUD = 2, WATER = 3 };

struct Material {
    int model;
    float density;       // kg/m^3 at rest
    float mu, lambda;    // Lame parameters, Pa (water: lambda is the bulk modulus)
    float alpha;         // sand: Drucker-Prager friction slope
    float cohesion;      // sand: tension it bears at its best dampness, Pa
    float compress, stretch, hardening;  // snow: elastic limits and hardening
    float yield;         // mud: yield stress, Pa
    float viscosity;     // mud, water: Pa s
};

MPM_HD Material elastic(int model, float density, float young, float poisson) {
    Material m = {};
    m.model = model;
    m.density = density;
    m.mu = young / (2.0f * (1.0f + poisson));
    m.lambda = young * poisson / ((1.0f + poisson) * (1.0f - 2.0f * poisson));
    return m;
}

// Dry sand, Drucker-Prager (Klar et al. 2016).
MPM_HD Material make_sand(float young = 1e6f, float poisson = 0.3f, float friction_deg = 35,
                          float density = 1600) {
    Material m = elastic(SAND, density, young, poisson);
    const float s = sinf(friction_deg * 3.14159265f / 180.0f);
    m.alpha = sqrtf(2.0f / 3.0f) * 2.0f * s / (3.0f - s);
    return m;
}
// Snow with the parameter set of Stomakhin et al. 2013.
MPM_HD Material make_snow(float young = 1.4e5f, float poisson = 0.2f, float density = 400) {
    Material m = elastic(SNOW, density, young, poisson);
    m.compress = 0.025f;
    m.stretch = 0.0075f;
    m.hardening = 10;
    return m;
}
// Bingham mud: rigid below the yield stress, viscous above it.
MPM_HD Material make_mud(float yield = 200, float viscosity = 20, float density = 1700) {
    Material m = elastic(MUD, density, 4e5f, 0.4f);
    m.yield = yield;
    m.viscosity = viscosity;
    return m;
}
// Weakly compressible water. A lower bulk modulus is faster but squashier.
MPM_HD Material make_water(float bulk = 1e6f, float viscosity = 1e-3f, float density = 1000) {
    Material m = {};
    m.model = WATER;
    m.density = density;
    m.lambda = bulk;
    m.viscosity = viscosity;
    return m;
}

// The per-particle `state`, zero at rest:
//   sand, mud  log volume gained while separated and stress-free
//   snow       det(F_plastic) - 1
//   water      det(F) - 1

// Projects principal log strains onto the sand yield surface. The stored
// expansion has to be compressed again before the sand carries load
// (Tampubolon et al. 2017). Cohesion shifts the tip of the cone into tension
// until the sand comes apart; pressing it together again restores the bond.
MPM_HD void project_sand(const Material& p, float e[3], float& state, float cohesion = 0) {
    const float tip = state > 0 ? 0.0f : 3.0f * cohesion / (3.0f * p.lambda + 2.0f * p.mu);
    for (int i = 0; i < 3; ++i) e[i] += state / 3.0f;
    const float tr = e[0] + e[1] + e[2];
    if (tr >= tip) {
        state = tr;
        e[0] = e[1] = e[2] = 0;
        return;
    }
    state = 0;
    float d[3];
    for (int i = 0; i < 3; ++i) d[i] = e[i] - tr / 3.0f;
    const float n = sqrtf(d[0] * d[0] + d[1] * d[1] + d[2] * d[2]);
    const float limit = p.alpha * (tip - tr) * (3.0f * p.lambda + 2.0f * p.mu) / (2.0f * p.mu);
    if (n > limit)
        for (int i = 0; i < 3; ++i) e[i] = tr / 3.0f + d[i] * (limit / n);
}

// Von Mises yield with viscous overstress, solved implicitly in time. In simple
// shear the stress is yield + viscosity * rate. Mud keeps its shear strength in
// tension but no negative pressure.
MPM_HD void project_mud(const Material& p, float e[3], float& state, float dt) {
    for (int i = 0; i < 3; ++i) e[i] += state / 3.0f;
    const float tr = e[0] + e[1] + e[2];
    float d[3];
    for (int i = 0; i < 3; ++i) d[i] = e[i] - tr / 3.0f;
    const float s = 2.0f * p.mu * sqrtf(d[0] * d[0] + d[1] * d[1] + d[2] * d[2]);
    const float y = 1.41421356f * p.yield;  // tensor norm of the shear yield stress
    float scale = 1;
    if (s > y) {
        const float r = p.viscosity > 0 ? p.mu * dt / p.viscosity : 1e30f;
        scale = (y + (s - y) / (1.0f + r)) / s;
    }
    state = tr > 0 ? tr : 0.0f;
    const float iso = tr > 0 ? 0.0f : tr / 3.0f;
    for (int i = 0; i < 3; ++i) e[i] = iso + d[i] * scale;
}

// Limited to a factor of 4.5: a few crushed grains would otherwise set a tiny
// time step for the whole scene.
MPM_HD float snow_hardening(const Material& p, float state) {
    return expf(fminf(fmaxf(-p.hardening * state, -3.0f), 1.5f));
}

// Water pressure (Tait). Water does not resist expansion, so sprays separate.
MPM_HD float water_pressure(const Material& p, float state) {
    if (state >= 0) return 0;
    return p.lambda / 7.0f * (powf(1.0f + state, -7.0f) - 1.0f);
}

// Capillary bridges hold damp sand together; dry and flooded sand has none.
// Dampness is the filled share of the pores and works best at one quarter.
MPM_HD float bond(float dampness) {
    return dampness < 0.25f ? 4.0f * dampness : fmaxf(0.0f, 1.0f - (dampness - 0.25f) / 0.6f);
}

// C is the velocity gradient of the step. F enters as the trial value and
// leaves as the elastic part.
MPM_HD Mat3 update_stress(const Material& p, const Mat3& C, float dt, Mat3& F, float& state,
                          float dampness = 0) {
    if (p.model == WATER) {
        const float rate = C.m[0][0] + C.m[1][1] + C.m[2][2];
        // The cap forgets most of the expansion of a spray, so that falling
        // drops merge back into the body without leaving voids.
        state = fminf(fmaxf((1.0f + state) * (1.0f + dt * rate) - 1.0f, -0.5f), 0.02f);
        F = identity3();
        const float J = 1.0f + state, pj = water_pressure(p, state) * J;
        Mat3 tau;
        for (int i = 0; i < 3; ++i)
            for (int j = 0; j < 3; ++j)
                tau.m[i][j] = p.viscosity * J * (C.m[i][j] + C.m[j][i] - (i == j ? rate * 2 / 3 : 0.0f)) -
                              (i == j ? pj : 0.0f);
        return tau;
    }
    Mat3 U, V;
    float s[3], tau[3];
    svd3(F, U, s, V);
    if (p.model == SNOW) {
        float before = 1, J = 1;
        for (int i = 0; i < 3; ++i) {
            before *= s[i];
            s[i] = fminf(fmaxf(s[i], 1.0f - p.compress), 1.0f + p.stretch);
            J *= s[i];
        }
        state = fminf(fmaxf((1.0f + state) * before / J, 0.1f), 10.0f) - 1.0f;
        const float h = snow_hardening(p, state);
        for (int i = 0; i < 3; ++i)
            tau[i] = h * (2.0f * p.mu * (s[i] - 1.0f) * s[i] + p.lambda * (J - 1.0f) * J);
    } else {
        float e[3];
        for (int i = 0; i < 3; ++i) e[i] = logf(fmaxf(s[i], 1e-4f));
        if (p.model == SAND) project_sand(p, e, state, p.cohesion * bond(dampness));
        else project_mud(p, e, state, dt);
        const float tr = e[0] + e[1] + e[2];
        for (int i = 0; i < 3; ++i) {
            s[i] = expf(e[i]);
            tau[i] = 2.0f * p.mu * e[i] + p.lambda * tr;
        }
    }
    F = mul_diag_t(U, s, V);
    return mul_diag_t(U, tau, U);
}

// Speed of the fastest wave, including the diffusion limit of explicit viscosity.
MPM_HD float wave_speed(const Material& p, float state, float dx) {
    if (p.model == WATER) {
        const float squeeze = state < 0 ? powf(1.0f + state, -8.0f) : 1.0f;
        return sqrtf(p.lambda * squeeze / p.density) + 4.0f * p.viscosity / (p.density * dx);
    }
    const float h = p.model == SNOW ? snow_hardening(p, state) : 1.0f;
    return sqrtf(h * (p.lambda + 2.0f * p.mu) / p.density);
}

}  // namespace mpm
