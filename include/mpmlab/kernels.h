// MLS-MPM per-particle and per-node work. Every backend calls these.
// SI units. Grid node i sits at (i - PAD) * dx, so the box walls are at 0
// and at `size`.
#pragma once
#include "mpmlab/sand.h"

namespace mpm {

constexpr int PAD = 3;

struct Params {
    int nx, ny, nz;       // nodes, including padding
    float dx;             // m
    Vec3 size;            // box, m
    Vec3 gravity;         // m/s^2
    float mass, volume;   // per particle: kg, m^3
    float wall_friction;  // Coulomb coefficient
    int walls;            // 0 leaves the floor and walls out (tests)
    SandParams sand;
};

struct Node { float px, py, pz, m; };  // momentum, then velocity after grid_node

struct ParticleView {
    Vec3 *x, *v;
    Mat3 *C, *F;
    float* volume;  // sand volume correction
};

struct Stencil { int i, j, k; float w[3][3]; float fx[3]; };

MPM_HD Stencil make_stencil(const Params& p, Vec3 x) {
    Stencil s;
    const float g[3] = {x.x / p.dx + PAD, x.y / p.dx + PAD, x.z / p.dx + PAD};
    int b[3];
    for (int a = 0; a < 3; ++a) {
        b[a] = (int)floorf(g[a] - 0.5f);
        const float f = g[a] - (float)b[a];
        s.fx[a] = f;
        s.w[a][0] = 0.5f * (1.5f - f) * (1.5f - f);
        s.w[a][1] = 0.75f - (f - 1.0f) * (f - 1.0f);
        s.w[a][2] = 0.5f * (f - 0.5f) * (f - 0.5f);
    }
    s.i = b[0]; s.j = b[1]; s.k = b[2];
    return s;
}

MPM_HD long long node_index(const Params& p, int i, int j, int k) {
    return i + (long long)p.nx * (j + (long long)p.ny * k);
}

// add(index, Node) accumulates one contribution.
template <class Add>
MPM_HD void p2g(const Params& p, const ParticleView& q, long long n, float dt, Add add) {
    Mat3 A = q.C[n];
    for (int a = 0; a < 3; ++a)
        for (int b = 0; b < 3; ++b) A.m[a][b] = (a == b ? 1.0f : 0.0f) + dt * A.m[a][b];
    Mat3 F = mul(A, q.F[n]);
    const Mat3 tau = update_sand(p.sand, F, q.volume[n]);
    q.F[n] = F;
    const float k = -dt * p.volume * 4.0f / (p.dx * p.dx);
    for (int a = 0; a < 3; ++a)
        for (int b = 0; b < 3; ++b) A.m[a][b] = k * tau.m[a][b] + p.mass * q.C[n].m[a][b];
    const Stencil s = make_stencil(p, q.x[n]);
    const Vec3 mv = q.v[n] * p.mass;
    for (int c = 0; c < 3; ++c)
        for (int b = 0; b < 3; ++b)
            for (int a = 0; a < 3; ++a) {
                const float w = s.w[0][a] * s.w[1][b] * s.w[2][c];
                const Vec3 d = {(a - s.fx[0]) * p.dx, (b - s.fx[1]) * p.dx, (c - s.fx[2]) * p.dx};
                const Vec3 m = (mv + mul(A, d)) * w;
                add(node_index(p, s.i + a, s.j + b, s.k + c), Node{m.x, m.y, m.z, w * p.mass});
            }
}

// Separating Coulomb contact against a surface with unit normal n.
MPM_HD Vec3 contact(Vec3 v, Vec3 n, float friction) {
    const float vn = dot(v, n);
    if (vn >= 0) return v;
    const Vec3 t = v - n * vn;
    const float speed = length(t), loss = -friction * vn;
    return speed > loss ? t * (1.0f - loss / speed) : Vec3{0, 0, 0};
}

MPM_HD void grid_node(const Params& p, Node& g, int i, int j, int k, float dt) {
    if (g.m <= 0) return;
    Vec3 v = Vec3{g.px, g.py, g.pz} * (1.0f / g.m) + p.gravity * dt;
    if (p.walls) {
        const float f = p.wall_friction;
        if (j <= PAD) v = contact(v, {0, 1, 0}, f);
        if (j >= p.ny - 1 - PAD) v = contact(v, {0, -1, 0}, f);
        if (i <= PAD) v = contact(v, {1, 0, 0}, f);
        if (i >= p.nx - 1 - PAD) v = contact(v, {-1, 0, 0}, f);
        if (k <= PAD) v = contact(v, {0, 0, 1}, f);
        if (k >= p.nz - 1 - PAD) v = contact(v, {0, 0, -1}, f);
    }
    g.px = v.x; g.py = v.y; g.pz = v.z;
}

MPM_HD void g2p(const Params& p, const ParticleView& q, long long n, float dt, const Node* grid) {
    const Stencil s = make_stencil(p, q.x[n]);
    Vec3 v = {0, 0, 0};
    Mat3 C = zero3();
    for (int c = 0; c < 3; ++c)
        for (int b = 0; b < 3; ++b)
            for (int a = 0; a < 3; ++a) {
                const float w = s.w[0][a] * s.w[1][b] * s.w[2][c];
                const Node& g = grid[node_index(p, s.i + a, s.j + b, s.k + c)];
                const float u[3] = {g.px * w, g.py * w, g.pz * w};
                const float d[3] = {a - s.fx[0], b - s.fx[1], c - s.fx[2]};
                v = v + Vec3{u[0], u[1], u[2]};
                for (int r = 0; r < 3; ++r)
                    for (int e = 0; e < 3; ++e) C.m[r][e] += u[r] * d[e] * (4.0f / p.dx);
            }
    Vec3 x = q.x[n] + v * dt;
    x.x = fminf(fmaxf(x.x, 0.0f), p.size.x);
    x.y = fminf(fmaxf(x.y, 0.0f), p.size.y);
    x.z = fminf(fmaxf(x.z, 0.0f), p.size.z);
    q.x[n] = x; q.v[n] = v; q.C[n] = C;
}

}  // namespace mpm
