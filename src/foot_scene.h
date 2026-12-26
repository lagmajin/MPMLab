#pragma once
#include "mpmlab/solver.h"
#include <fstream>
#include <random>
#include <stdexcept>
namespace mpm {
inline void foot_scene(Material mat, int stride, int kick, int capture, Params &p, Collider &c,
                       Particles &q) {
    const float dx = .004f * stride;
    p = make_params({.4f, .18f, .32f}, dx, mat);
    p.wall_friction = .72f;

    c.h = .002f;
    c.origin = {-.144f, -.012f, -.066f};
    c.nx = 145;
    c.ny = 37;
    c.nz = 67;
    c.band = .02f;
    c.radius = .16f;
    c.friction = .55f;
    c.phi.resize(c.nx * c.ny * c.nz);
    std::ifstream input(capture == 2 ? "build/held.bin" : "build/other.bin", std::ios::binary);
    if (!input.read((char *)c.phi.data(), c.phi.size() * 4))
        throw std::runtime_error("run julia src/footprint.jl first");
    c.motion = {{0, {.20f, .119f, .16f}, {0, 0, 0, 1}},   {.25, {.20f, .056f, .16f}, {0, 0, 0, 1}},
                {.46, {.20f, .032f, .16f}, {0, 0, 0, 1}}, {.65, {.20f, .032f, .16f}, {0, 0, 0, 1}},
                {.84, {.20f, .065f, .16f}, {0, 0, 0, 1}}, {1.1, {.20f, .165f, .16f}, {0, 0, 0, 1}}};

    std::mt19937 rng(353);
    std::uniform_real_distribution<float> jitter(-.00042f, .00042f);
    for (int z = 0; z < 160; z += stride)
        for (int y = 0; y < 24; y += stride)
            for (int x = 0; x < 200; x += stride)
                q.add({.002f * x + stride * (.001f + jitter(rng)), .002f * y + stride * (.001f + jitter(rng)),
                       .002f * z + stride * (.001f + jitter(rng))},
                      {});
    if (kick == 2) {
        c.motion[4] = {.69, {.26f, .044f, .16f}, {0, 0, 0, 1}};
        c.motion[5].T.x += .06f;
    } else if (kick) {
        // Separate toe-off sensitivity run with a forward scrape.
        c.motion[4].T.x += .09f;
        c.motion[5].T.x += .09f;
    }
}
} // namespace mpm
