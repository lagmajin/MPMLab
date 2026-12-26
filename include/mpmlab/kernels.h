// MLS-MPM per-particle and per-node work. Every backend calls these.
// SI units. Grid node i sits at (i - PAD) * dx, so the box walls are at 0
// and at `size`.
#pragma once
#include "mpmlab/collider.h"
#include "mpmlab/materials.h"

namespace mpm {

constexpr int PAD = 3;
constexpr int MAX_MATERIALS = 4;

struct Params {
    int nx, ny, nz;       // nodes, including padding
    float dx;             // m
    Vec3 size;            // box, m
    Vec3 gravity;         // m/s^2
    float volume;         // m^3 per particle at rest
    float wall_friction;  // Coulomb coefficient
    int walls;            // 0 leaves the floor and walls out (tests)
    int material_count;
    Material materials[MAX_MATERIALS];
};

struct Node { float px, py, pz, m; };  // momentum, then velocity after grid_node

struct ParticleView {
    Vec3 *x, *v;
    Mat3 *C, *F;
    float* state;         // see materials.h
    const int* material;  // index into Params::materials
    // Set by a coupled solver, or null. Indexed by id, or by n if id is null.
    const Vec3* push;     // extra acceleration, m/s^2
    const float* damp;    // filled share of the pores of sand, 0..1
    const int* id;
    const float* volume_scale = nullptr; // external, upload order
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

// Sparse grid: blocks of 4^3 nodes. `table` maps a block coordinate to its
// slot in the node array, or -1. A null table means a dense grid.
constexpr int BLOCK_NODES = 64;

MPM_HD int block_count(int nodes) { return (nodes + 3) >> 2; }
MPM_HD long long table_size(const Params& p) {
    return (long long)block_count(p.nx) * block_count(p.ny) * block_count(p.nz);
}
MPM_HD long long block_index(const Params& p, int bi, int bj, int bk) {
    return bi + (long long)block_count(p.nx) * (bj + (long long)block_count(p.ny) * bk);
}

// Calls fn(corner 0..7, block index) for the 1 to 8 blocks a stencil touches.
template <class Fn>
MPM_HD void for_blocks(const Params& p, const Stencil& s, Fn fn) {
    const int i = s.i >> 2, j = s.j >> 2, k = s.k >> 2;
    const int ei = ((s.i + 2) >> 2) - i, ej = ((s.j + 2) >> 2) - j, ek = ((s.k + 2) >> 2) - k;
    for (int c = 0; c <= ek; ++c)
        for (int b = 0; b <= ej; ++b)
            for (int a = 0; a <= ei; ++a) fn(a + 2 * b + 4 * c, block_index(p, i + a, j + b, k + c));
}

struct SlotReader {
    const int* table;
    long long* slot;
    MPM_HD void operator()(int corner, long long block) const { slot[corner] = table[block]; }
};

// Node index of stencil entry (a, b, c) in either layout.
struct Locator {
    const Params& p;
    const Stencil& s;
    bool sparse;
    long long slot[8];
    MPM_HD Locator(const Params& p_, const Stencil& s_, const int* table)
        : p(p_), s(s_), sparse(table != nullptr) {
        if (sparse) for_blocks(p, s, SlotReader{table, slot});
    }
    MPM_HD long long operator()(int a, int b, int c) const {
        const int i = s.i + a, j = s.j + b, k = s.k + c;
        if (!sparse) return node_index(p, i, j, k);
        const int corner = ((i >> 2) - (s.i >> 2)) + 2 * ((j >> 2) - (s.j >> 2)) +
                           4 * ((k >> 2) - (s.k >> 2));
        return slot[corner] * BLOCK_NODES + (i & 3) + 4 * ((j & 3) + 4 * (k & 3));
    }
};

// add(index, Node) accumulates one contribution.
template <class Add>
MPM_HD void p2g(const Params& p, const ParticleView& q, long long n, float dt, const int* table,
                Add add) {
    const Material& mat = p.materials[q.material[n]];
    const float volume = p.volume * (q.volume_scale ? q.volume_scale[q.id ? q.id[n] : n] : 1.f);
    const float mass = volume * mat.density;
    Mat3 A = q.C[n];
    for (int a = 0; a < 3; ++a)
        for (int b = 0; b < 3; ++b) A.m[a][b] = (a == b ? 1.0f : 0.0f) + dt * A.m[a][b];
    Mat3 F = mul(A, q.F[n]);
    const Mat3 tau = update_stress(mat, q.C[n], dt, F, q.state[n], q.damp ? q.damp[q.id ? q.id[n] : n] : 0.0f);
    q.F[n] = F;
    const float k = -dt * volume * 4.0f / (p.dx * p.dx);
    for (int a = 0; a < 3; ++a)
        for (int b = 0; b < 3; ++b) A.m[a][b] = k * tau.m[a][b] + mass * q.C[n].m[a][b];
    const Stencil s = make_stencil(p, q.x[n]);
    const Locator at(p, s, table);
    const Vec3 mv = (q.push ? q.v[n] + q.push[q.id ? q.id[n] : n] * dt : q.v[n]) * mass;
    for (int c = 0; c < 3; ++c)
        for (int b = 0; b < 3; ++b)
            for (int a = 0; a < 3; ++a) {
                const float w = s.w[0][a] * s.w[1][b] * s.w[2][c];
                const Vec3 d = {(a - s.fx[0]) * p.dx, (b - s.fx[1]) * p.dx, (c - s.fx[2]) * p.dx};
                const Vec3 m = (mv + mul(A, d)) * w;
                add(at(a, b, c), Node{m.x, m.y, m.z, w * mass});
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

// How fast a signal can cross the grid at particle n: motion plus waves.
MPM_HD float signal_speed(const Params& p, const ParticleView& q, long long n) {
    return length(q.v[n]) + wave_speed(p.materials[q.material[n]], q.state[n], p.dx);
}

MPM_HD Vec3 node_position(const Params& p, int i, int j, int k) {
    return {(i - PAD) * p.dx, (j - PAD) * p.dx, (k - PAD) * p.dx};
}

// What a node adds to the implicit velocity solve of the bodies it is inside.
// Call before grid_node, while the node still holds momentum. add(slot, value).
template <class Add>
MPM_HD void body_node(const Params& p, const Node& g, int i, int j, int k, float dt,
                      const ColliderSet& set, Add add) {
    if (g.m <= 0) return;
    const Vec3 v = Vec3{g.px, g.py, g.pz} * (1.0f / g.m) + p.gravity * dt;
    const Vec3 x = node_position(p, i, j, k);
    for (int c = 0; c < set.count; ++c) {
        if (set.item[c].body < 0) continue;
        Vec3 n;
        if (sample(set.item[c], x, n) >= 0 || !(dot(n, n) > 0)) continue;
        if (dot(v - velocity_at(set.item[c], x), n) >= 0) continue;
        const Vec3 rn = cross(x - set.item[c].T, n);
        const float J[6] = {n.x, n.y, n.z, rn.x, rn.y, rn.z};
        int slot = c * BODY_SUMS;
        for (int a = 0; a < 6; ++a)
            for (int b = a; b < 6; ++b) add(slot++, (double)g.m * J[a] * J[b]);
        for (int a = 0; a < 6; ++a) add(slot++, (double)g.m * J[a] * dot(n, v));
    }
}

struct NoSink { MPM_HD void operator()(int, double) const {} };

// add(slot, value) receives the impulse each body takes from this node.
template <class Add>
MPM_HD void grid_node(const Params& p, Node& g, int i, int j, int k, float dt,
                      const ColliderSet& set, Add add) {
    if (g.m <= 0) return;
    Vec3 v = Vec3{g.px, g.py, g.pz} * (1.0f / g.m) + p.gravity * dt;
    const Vec3 x = node_position(p, i, j, k);
    for (int c = 0; c < set.count; ++c) {
        const Vec3 before = v;
        Vec3 n;
        if (sample(set.item[c], x, n) >= 0) continue;
        const Vec3 u = velocity_at(set.item[c], x);
        v = dot(n, n) > 0 ? u + contact(v - u, n, set.item[c].friction) : u;
        if (set.item[c].body >= 0) {
            const Vec3 J = (before - v) * g.m, A = cross(x - set.item[c].T, J);
            const int slot = c * BODY_SUMS + 27;
            add(slot, J.x); add(slot + 1, J.y); add(slot + 2, J.z);
            add(slot + 3, A.x); add(slot + 4, A.y); add(slot + 5, A.z);
        }
    }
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

MPM_HD void g2p(const Params& p, const ParticleView& q, long long n, float dt, const Node* grid,
                const int* table, const ColliderSet& set) {
    const Stencil s = make_stencil(p, q.x[n]);
    const Locator at(p, s, table);
    Vec3 v = {0, 0, 0};
    Mat3 C = zero3();
    for (int c = 0; c < 3; ++c)
        for (int b = 0; b < 3; ++b)
            for (int a = 0; a < 3; ++a) {
                const float w = s.w[0][a] * s.w[1][b] * s.w[2][c];
                const Node& g = grid[at(a, b, c)];
                const float u[3] = {g.px * w, g.py * w, g.pz * w};
                const float d[3] = {a - s.fx[0], b - s.fx[1], c - s.fx[2]};
                v = v + Vec3{u[0], u[1], u[2]};
                for (int r = 0; r < 3; ++r)
                    for (int e = 0; e < 3; ++e) C.m[r][e] += u[r] * d[e] * (4.0f / p.dx);
            }
    Vec3 x = q.x[n] + v * dt;
    for (int c = 0; c < set.count; ++c) {  // catch what the grid let through
        Vec3 m;
        const float d = sample(set.item[c], x, m);
        if (d < 0) x = x - m * d;
    }
    x.x = fminf(fmaxf(x.x, 0.0f), p.size.x);
    x.y = fminf(fmaxf(x.y, 0.0f), p.size.y);
    x.z = fminf(fmaxf(x.z, 0.0f), p.size.z);
    q.x[n] = x; q.v[n] = v; q.C[n] = C;
}

// Grid coordinates of node n (0..63) of the slot that holds `block`.
MPM_HD void sparse_coords(const Params& p, long long block, int n, int& i, int& j, int& k) {
    const long long bx = block_count(p.nx), by = block_count(p.ny);
    i = (int)(block % bx) * 4 + (n & 3);
    j = (int)(block / bx % by) * 4 + ((n >> 2) & 3);
    k = (int)(block / (bx * by)) * 4 + (n >> 4);
}

}  // namespace mpm
