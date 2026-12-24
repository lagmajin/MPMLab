#include "mpmlab/water.h"

#include <algorithm>
#include <cmath>
#include <random>
#include <stdexcept>

namespace mpm {

Water::Water(Vec3 size, float h, bool open_end) : size_(size), h_(h), open_(open_end) {
    if (!(h > 0)) throw std::invalid_argument("water cell size must be positive");
    const float s[3] = {size.x, size.y, size.z};
    // One layer of cells around the box, so a stencil never leaves the grid.
    for (int a = 0; a < 3; ++a) n_[a] = std::max(1, (int)std::lround(s[a] / h)) + 2;
    size_ = {(n_[0] - 2) * h, (n_[1] - 2) * h, (n_[2] - 2) * h};
    stride_[0] = 1;
    stride_[1] = n_[0];
    stride_[2] = n_[0] * n_[1];
    grid_.resize((size_t)n_[0] * n_[1] * n_[2]);
}

void Water::fill_box(Vec3 corner, Vec3 extent, Vec3 velocity, unsigned seed) {
    std::mt19937 rng(seed);
    auto jitter = [&] { return (float)(rng() >> 8) / 16777216.0f; };
    const float d = h_ / 2;
    const int n[3] = {(int)std::lround(extent.x / d), (int)std::lround(extent.y / d), (int)std::lround(extent.z / d)};
    for (int k = 0; k < n[2]; ++k)
        for (int j = 0; j < n[1]; ++j)
            for (int i = 0; i < n[0]; ++i) {
                const float a = jitter(), b = jitter(), c = jitter();
                drops_.push_back({corner + Vec3{i + a, j + b, k + c} * d, velocity, 0});
            }
}

float Water::max_speed() const {
    float s = 0;
    for (const WaterParticle& p : drops_) s = std::max(s, dot(p.v, p.v));
    return std::sqrt(s);
}

int Water::cell_of(Vec3 x) const {
    return (int)(x.x / h_ + 1) + stride_[1] * (int)(x.y / h_ + 1) + stride_[2] * (int)(x.z / h_ + 1);
}

template <class Fn>
void Water::around(Vec3 x, int axis, Fn fn) const {
    const float g[3] = {x.x / h_ + 1, x.y / h_ + 1, x.z / h_ + 1};
    int base = 0;
    float f[3];
    for (int a = 0; a < 3; ++a) {
        const float y = std::min(std::max(g[a] - (a == axis ? 0.0f : 0.5f), 0.0f), n_[a] - 1.001f);
        base += (int)y * stride_[a];
        f[a] = y - (int)y;
    }
    for (int k = 0; k < 8; ++k)
        fn(base + (k & 1) + stride_[1] * ((k >> 1) & 1) + stride_[2] * (k >> 2),
           (k & 1 ? f[0] : 1 - f[0]) * (k & 2 ? f[1] : 1 - f[1]) * (k & 4 ? f[2] : 1 - f[2]));
}

void Water::project(float dt) {
    // Successive over-relaxation of the divergence. Faces to air are free,
    // walls are fixed. Cells of one color share no face.
    for (int sweep = 0; sweep < iterations; ++sweep)
        for (int color = 0; color < 2; ++color)
            for (int i : wet_[color]) {
                Cell* c = &grid_[(size_t)i];
                const int at[3] = {i % n_[0], i / stride_[1] % n_[1], i / stride_[2]};
                bool lower[3], upper[3];
                int faces = 0;
                // Water only fills the pores, so sand lowers the target density.
                float div = -0.012f * h_ / dt * std::min(std::max(c->density - (1.02f - c->solid), 0.0f), 0.25f);
                for (int a = 0; a < 3; ++a) {
                    lower[a] = at[a] > 1;
                    upper[a] = at[a] < n_[a] - 2 || (a == 0 && open_);
                    faces += lower[a] + upper[a];
                    div += c[stride_[a]].u[a] - c->u[a];
                }
                const float dp = 1.78f * div / faces;
                c->dp += dp;
                for (int a = 0; a < 3; ++a) {
                    if (lower[a]) c->u[a] += dp;
                    if (upper[a]) c[stride_[a]].u[a] -= dp;
                }
            }
}

void Water::step(float dt, const Params& sand, const Particles& grains, std::vector<Vec3>& push,
                 std::vector<float>& immersed) {
    std::fill(grid_.begin(), grid_.end(), Cell{});
    const float mass = particle_mass();
    for (WaterParticle& p : drops_) {
        p.v = p.v + gravity * dt;
        grid_[(size_t)cell_of(p.x)].wet = true;
        around(p.x, -1, [&](int i, float w) { grid_[(size_t)i].density += w / 8; });
        const float v[3] = {p.v.x, p.v.y, p.v.z};
        for (int a = 0; a < 3; ++a)
            around(p.x, a, [&](int i, float w) {
                grid_[(size_t)i].u[a] += w * v[a];
                grid_[(size_t)i].mass[a] += w;
            });
    }
    for (Cell& c : grid_)
        for (int a = 0; a < 3; ++a) {
            if (c.mass[a] > 0) c.u[a] /= c.mass[a];
            c.mass[a] *= mass;
            c.before[a] = c.u[a];
        }

    const float full = 1600 * h_ * h_ * h_;
    for (size_t n = 0; n < grains.size(); ++n) {
        const float m = sand.volume * sand.materials[grains.material[n]].density;
        around(grains.x[n], -1, [&](int i, float w) { grid_[(size_t)i].solid += w * m; });
    }
    for (Cell& c : grid_) c.solid = 0.6f * std::min(c.solid / full, 1.0f);
    wet_[0].clear();
    wet_[1].clear();
    for (int k = 1; k < n_[2] - 1; ++k)
        for (int j = 1; j < n_[1] - 1; ++j)
            for (int i = 1; i < n_[0] - 1; ++i) {
                const int c = i + stride_[1] * j + stride_[2] * k;
                if (!grid_[(size_t)c].wet) continue;
                if (i == 1) grid_[(size_t)c].u[0] = 0;
                if (j == 1) grid_[(size_t)c].u[1] = 0;
                if (k == 1) grid_[(size_t)c].u[2] = 0;
                if (i == n_[0] - 2 && !open_) grid_[(size_t)c + 1].u[0] = 0;
                if (j == n_[1] - 2) grid_[(size_t)(c + stride_[1])].u[1] = 0;
                if (k == n_[2] - 2) grid_[(size_t)(c + stride_[2])].u[2] = 0;
                wet_[(i + j + k) & 1].push_back(c);
            }
    project(dt);

    // Drag. Each face relaxes the relative velocity of its water and sand by an
    // implicit two-body exchange, so it cannot overshoot, and what the water
    // loses the sand receives. It acts on the projected flow: still water then
    // drags nothing, and the weight of the water is carried by pressure alone.
    for (size_t n = 0; n < grains.size(); ++n) {
        const float m = sand.volume * sand.materials[grains.material[n]].density;
        const float v[3] = {grains.v[n].x, grains.v[n].y, grains.v[n].z};
        for (int a = 0; a < 3; ++a)
            around(grains.x[n], a, [&](int i, float w) {
                grid_[(size_t)i].sand[a] += w * m;
                grid_[(size_t)i].push[a] += w * m * v[a];  // sand momentum for now
            });
    }
    for (Cell& c : grid_)
        for (int a = 0; a < 3; ++a) {
            const float ms = c.sand[a], mw = c.mass[a];
            if (ms <= 0) continue;
            const float vs = c.push[a] / ms;
            c.push[a] = 0;
            if (mw <= 0) continue;
            // Kozeny-Carman: resistance rises steeply as the pores close.
            const float phi = 0.6f * std::min(ms / full, 1.0f);
            const float tight = phi / 0.6f, open = 0.4f / (1 - phi);
            const float share = 1 - std::exp(-dt * drag * tight * tight * open * open * open);
            const float impulse = ms * mw / (ms + mw) * (vs - c.u[a]) * share;
            c.u[a] += impulse / mw;
            c.push[a] = -impulse / (ms * dt);
        }
    for (int color = 0; color < 2; ++color)
        for (int i : wet_[color]) {
            Cell* cell = &grid_[(size_t)i];
            const int at[3] = {i % n_[0], i / stride_[1] % n_[1], i / stride_[2]};
            for (int a = 0; a < 3; ++a) {
                if (at[a] == 1) cell->u[a] = 0;
                if (at[a] == n_[a] - 2 && !(a == 0 && open_)) cell[stride_[a]].u[a] = 0;
            }
        }
    push.resize(grains.size());
    immersed.resize(grains.size());
    for (size_t n = 0; n < grains.size(); ++n) {
        float p[3] = {0, 0, 0}, depth = 0;
        for (int a = 0; a < 3; ++a)
            around(grains.x[n], a, [&](int i, float w) { p[a] += w * grid_[(size_t)i].push[a]; });
        around(grains.x[n], -1, [&](int i, float w) { depth += w * grid_[(size_t)i].density; });
        // Pores hold less water than open space does.
        float solid = 0;
        around(grains.x[n], -1, [&](int i, float w) { solid += w * grid_[(size_t)i].solid; });
        immersed[n] = std::min(depth / (0.6f * (1 - solid)), 1.0f);
        push[n] = {p[0], p[1], p[2]};
    }

    // The corrections add up to the pressure, which pushes on the grains. At
    // rest that is buoyancy; under a slope of the water table it is seepage.
    for (int color = 0; color < 2; ++color)
        for (int i : wet_[color]) grid_[(size_t)i].p = std::max(0.0f, -grid_[(size_t)i].dp * 1000 * h_ / dt);
    for (size_t n = 0; n < grains.size(); ++n) {
        if (immersed[n] <= 0) continue;
        const Vec3 x = grains.x[n];
        float g[3];
        for (int a = 0; a < 3; ++a) {
            Vec3 d = {a == 0 ? h_ / 2 : 0, a == 1 ? h_ / 2 : 0, a == 2 ? h_ / 2 : 0};
            // Stay inside the box, where the pressure is defined.
            Vec3 lo = x - d, hi = x + d;
            float* low = a == 0 ? &lo.x : a == 1 ? &lo.y : &lo.z;
            float* high = a == 0 ? &hi.x : a == 1 ? &hi.y : &hi.z;
            const float end = a == 0 ? size_.x : a == 1 ? size_.y : size_.z;
            *low = std::max(*low, 0.5f * h_);
            *high = std::min(*high, end - 0.5f * h_);
            *low = std::min(*low, *high - 0.5f * h_);
            g[a] = (pressure(hi) - pressure(lo)) / (*high - *low);
        }
        Vec3 acc = Vec3{g[0], g[1], g[2]} * (-0.6f * immersed[n] / sand.materials[grains.material[n]].density);
        const float size = length(acc);
        if (size > 3 * 9.81f) acc = acc * (3 * 9.81f / size);
        push[n] = push[n] + acc;
    }

    size_t kept = 0;
    for (const WaterParticle& p : drops_) {
        WaterParticle q = p;
        const float v[3] = {p.v.x, p.v.y, p.v.z};
        float next[3], shock = 0, slip = 0;
        for (int a = 0; a < 3; ++a) {
            float pic = 0, change = 0;
            around(p.x, a, [&](int i, float w) {
                const Cell& c = grid_[(size_t)i];
                pic += w * c.u[a];
                change += w * (c.u[a] - c.before[a]);
            });
            shock += change * change;
            slip += (v[a] + change - pic) * (v[a] + change - pic);
            next[a] = 0.96f * (v[a] + change) + 0.04f * pic;
        }
        // White water: hard corrections and shear near the free surface.
        const int c = cell_of(p.x);
        bool exposed = false;
        for (int a = 0; a < 3; ++a) exposed |= !grid_[(size_t)(c - stride_[a])].wet || !grid_[(size_t)(c + stride_[a])].wet;
        const float hit = exposed ? std::clamp((shock - 0.07f) * 2.5f, 0.0f, 1.0f) * std::min(1.0f, 0.2f + 2 * slip) : 0.0f;
        q.air = std::max(p.air * std::exp(-dt * (exposed ? 0.9f : 1.6f)), hit);
        q.v = {next[0], next[1], next[2]};
        q.x = p.x + q.v * dt;
        if (open_ && q.x.x >= size_.x) continue;
        auto wall = [&](float& x, float& u, float end) {
            const float e = 0.01f * h_;
            if (x < e) { x = e; u = std::max(u, 0.0f); }
            if (x > end - e) { x = end - e; u = std::min(u, 0.0f); }
        };
        wall(q.x.x, q.v.x, size_.x);
        wall(q.x.y, q.v.y, size_.y);
        wall(q.x.z, q.v.z, size_.z);
        // Aerated water throws off whitewater.
        if (hit > 0.15f && foam_.size() < foam_limit && random() < foam_rate * hit * dt) {
            const Vec3 jitter = Vec3{random() - 0.5f, random() - 0.5f, random() - 0.5f} * h_;
            Vec3 at = q.x + jitter;
            at = {std::clamp(at.x, 0.0f, size_.x), std::clamp(at.y, 0.0f, size_.y), std::clamp(at.z, 0.0f, size_.z)};
            foam_.push_back({at, q.v + jitter * 8.0f, 0.5f + random(), SPRAY});
        }
        drops_[kept++] = q;
    }
    drops_.resize(kept);
    update_foam(dt);
}

float Water::pressure(Vec3 x) const {
    float p = 0;
    around(x, -1, [&](int i, float w) { p += w * grid_[(size_t)i].p; });
    return p;
}

// Spray flies, foam rides the surface, bubbles rise while dragged along.
void Water::update_foam(float dt) {
    size_t kept = 0;
    for (FoamParticle f : foam_) {
        float depth = 0;
        around(f.x, -1, [&](int i, float w) { depth += w * grid_[(size_t)i].density; });
        f.kind = depth < 0.3f ? SPRAY : depth < 0.8f ? FOAM : BUBBLE;
        float u[3];
        for (int a = 0; a < 3; ++a) {
            u[a] = 0;
            around(f.x, a, [&](int i, float w) { u[a] += w * grid_[(size_t)i].u[a]; });
        }
        const Vec3 flow = {u[0], u[1], u[2]};
        if (f.kind == SPRAY) {
            f.v = f.v + gravity * dt;
        } else if (f.kind == FOAM) {
            f.v = flow;
            f.life -= dt;
        } else {
            const float follow = 1 - std::exp(-dt * 20);
            f.v = f.v + (flow - f.v) * follow - gravity * (2 * dt);
        }
        f.x = f.x + f.v * dt;
        if (open_ && f.x.x >= size_.x) continue;
        if (f.x.y <= 0 && f.kind == SPRAY) f.life -= 8 * dt;  // splashed down
        f.x = {std::clamp(f.x.x, 0.0f, size_.x), std::clamp(f.x.y, 0.0f, size_.y), std::clamp(f.x.z, 0.0f, size_.z)};
        if (f.life > 0) foam_[kept++] = f;
    }
    foam_.resize(kept);
}

}  // namespace mpm
