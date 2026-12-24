// Path tracer for particle surfaces. The CPU and CUDA renderers share it.
//
// Particles are splatted into a dense grid of density and rest position. The
// surface is a level of the density; the rest position moves with the
// material, so color and grain stick to it instead of swimming.
#pragma once
#include "mpmlab/collider.h"

namespace mpm {

constexpr float PI = 3.14159265f;
constexpr int BRICK = 8;

struct Look {
    Vec3 albedo;
    float gloss;      // reflectance at normal incidence of a wet or polished coat
    float roughness;  // of that coat
    float grain;      // size of a color grain, m
    float speckle;    // color variation between grains
    float bump, bump_size;  // normal perturbation and its scale, m
    float radius;     // splat radius in units of the simulation dx
    float level;      // density of the surface, 1 is rest density
};

struct Camera { Vec3 eye, target; float fov, aperture; };

struct Cell { float density; Vec3 rest; float damp; };

constexpr int MAX_SPHERES = 4;
// Quarters of the surface alternate between two shades, so that rolling shows.
struct Sphere { Vec3 c; float r; Mat3 R; Vec3 albedo; };

struct RenderParams {
    int nx, ny, nz;       // splat grid
    int bx, by, bz;       // bricks of BRICK^3 cells
    float h;              // grid spacing; the grid starts at `origin`
    float floor_row;      // in grid rows, see density_at()
    Vec3 origin;
    float radius, particle_volume;
    Look look;
    Vec3 eye, right, up, forward;  // right and up are scaled to the image plane
    float focus, aperture;
    int width, height, frame;
    Vec3 ball;            // collider drawn in the scene
    float ball_radius;
    Vec3 floor;           // albedo
    Vec3 haze_albedo;
    float water_radius, water_volume;  // per water particle; radius 0 means no water
    int sphere_count;
    Sphere spheres[MAX_SPHERES];       // rigid bodies that move and turn
};

// A puff of dust: `area` is its optical cross-section, spread over `radius`.
struct HazePoint { Vec3 x; float radius, area; };

// haze is the extinction per meter on the same grid, or null without dust.
struct Scene { const Cell* cells; const float* bricks; const float* haze; const float* haze_bricks;
               const float* water; const float* water_bricks; };

MPM_HD Vec3 mulv(Vec3 a, Vec3 b) { return {a.x * b.x, a.y * b.y, a.z * b.z}; }
MPM_HD Vec3 normalize(Vec3 a) { return a * (1.0f / fmaxf(length(a), 1e-20f)); }
MPM_HD Vec3 mix(Vec3 a, Vec3 b, float t) { return a * (1 - t) + b * t; }
MPM_HD float clamp01(float x) { return fminf(fmaxf(x, 0.0f), 1.0f); }

MPM_HD unsigned hash(unsigned x) {
    x = (x ^ 61u) ^ (x >> 16);
    x *= 9u;
    x ^= x >> 4;
    x *= 0x27d4eb2du;
    return x ^ (x >> 15);
}
MPM_HD float hash3(int x, int y, int z) {
    return (float)(hash((unsigned)x * 73856093u ^ hash((unsigned)y * 19349663u ^ hash((unsigned)z))) >> 8) / 16777216.0f;
}
struct Random {
    unsigned s;
    MPM_HD float next() {
        s = s * 747796405u + 2891336453u;
        unsigned w = ((s >> ((s >> 28) + 4u)) ^ s) * 277803737u;
        return (float)(((w >> 22) ^ w) >> 8) / 16777216.0f;
    }
};

MPM_HD float noise(Vec3 p) {
    const float fx = floorf(p.x), fy = floorf(p.y), fz = floorf(p.z);
    const int i = (int)fx, j = (int)fy, k = (int)fz;
    float a = p.x - fx, b = p.y - fy, c = p.z - fz;
    a = a * a * (3 - 2 * a); b = b * b * (3 - 2 * b); c = c * c * (3 - 2 * c);
    float r = 0;
    for (int n = 0; n < 8; ++n)
        r += (n & 1 ? a : 1 - a) * (n & 2 ? b : 1 - b) * (n & 4 ? c : 1 - c) *
             hash3(i + (n & 1), j + ((n >> 1) & 1), k + (n >> 2));
    return r;
}

// add(index, Cell) accumulates; rest is weighted by density.
template <class Add>
MPM_HD void splat(const RenderParams& p, Vec3 x, Vec3 rest, float damp, Add add) {
    const Vec3 g = (x - p.origin) * (1 / p.h);
    const float r = p.radius / p.h;
    const int i0 = (int)fmaxf(ceilf(g.x - r), 0), i1 = (int)fminf(floorf(g.x + r), (float)p.nx - 1);
    const int j0 = (int)fmaxf(ceilf(g.y - r), 0), j1 = (int)fminf(floorf(g.y + r), (float)p.ny - 1);
    const int k0 = (int)fmaxf(ceilf(g.z - r), 0), k1 = (int)fminf(floorf(g.z + r), (float)p.nz - 1);
    const float peak = 315.0f / (64.0f * PI) * p.particle_volume / (p.radius * p.radius * p.radius);
    for (int k = k0; k <= k1; ++k)
        for (int j = j0; j <= j1; ++j)
            for (int i = i0; i <= i1; ++i) {
                const Vec3 d = {i - g.x, j - g.y, k - g.z};
                const float q = 1 - dot(d, d) / (r * r);
                if (q <= 0) continue;
                const float w = peak * q * q * q;
                add(i + (long long)p.nx * (j + (long long)p.ny * k), Cell{w, rest * w, damp * w});
            }
}

template <class Add>
MPM_HD void splat_haze(const RenderParams& p, const HazePoint& q, Add add) {
    const Vec3 g = (q.x - p.origin) * (1 / p.h);
    const float r = fmaxf(q.radius / p.h, 1.5f), size = r * p.h;
    const int i0 = (int)fmaxf(ceilf(g.x - r), 0), i1 = (int)fminf(floorf(g.x + r), (float)p.nx - 1);
    const int j0 = (int)fmaxf(ceilf(g.y - r), 0), j1 = (int)fminf(floorf(g.y + r), (float)p.ny - 1);
    const int k0 = (int)fmaxf(ceilf(g.z - r), 0), k1 = (int)fminf(floorf(g.z + r), (float)p.nz - 1);
    const float peak = 315.0f / (64.0f * PI) * q.area / (size * size * size);
    for (int k = k0; k <= k1; ++k)
        for (int j = j0; j <= j1; ++j)
            for (int i = i0; i <= i1; ++i) {
                const Vec3 d = {i - g.x, j - g.y, k - g.z};
                const float w = 1 - dot(d, d) / (r * r);
                if (w > 0) add(i + (long long)p.nx * (j + (long long)p.ny * k), peak * w * w * w);
            }
}

MPM_HD float value_of(const Cell& c) { return c.density; }
MPM_HD float value_of(float c) { return c; }

// Highest value a trilinear lookup inside the brick can return.
template <class T>
MPM_HD float brick_max(const RenderParams& p, const T* cells, long long b) {
    const int i0 = (int)(b % p.bx) * BRICK, j0 = (int)(b / p.bx % p.by) * BRICK,
              k0 = (int)(b / ((long long)p.bx * p.by)) * BRICK;
    float m = 0;
    for (int k = k0; k <= k0 + BRICK && k < p.nz; ++k)
        for (int j = j0; j <= j0 + BRICK && j < p.ny; ++j)
            for (int i = i0; i <= i0 + BRICK && i < p.nx; ++i)
                m = fmaxf(m, value_of(cells[i + (long long)p.nx * (j + (long long)p.ny * k)]));
    return m;
}

// Trilinear lookup, g in grid units. Outside the grid the value is zero.
template <class T>
MPM_HD float lookup(const RenderParams& p, const T* cells, Vec3 g) {
    if (!(g.x >= 0 && g.y >= 0 && g.z >= 0 && g.x < p.nx - 1 && g.y < p.ny - 1 && g.z < p.nz - 1)) return 0;
    const int i = (int)g.x, j = (int)g.y, k = (int)g.z;
    const float a = g.x - i, b = g.y - j, c = g.z - k;
    const long long row = p.nx, layer = row * p.ny;
    const T* f = cells + i + row * j + layer * k;
    const float x0 = value_of(f[0]) * (1 - a) + value_of(f[1]) * a;
    const float x1 = value_of(f[row]) * (1 - a) + value_of(f[row + 1]) * a;
    const float x2 = value_of(f[layer]) * (1 - a) + value_of(f[layer + 1]) * a;
    const float x3 = value_of(f[layer + row]) * (1 - a) + value_of(f[layer + row + 1]) * a;
    return (x0 * (1 - b) + x1 * b) * (1 - c) + (x2 * (1 - b) + x3 * b) * c;
}

// Near the floor the density is taken half a cell up: a splat thins out there
// because nothing lies below, and the material would seem to float.
MPM_HD float density_at(const RenderParams& p, const Scene& s, Vec3 g) {
    g.y = fmaxf(g.y, p.floor_row);
    return lookup(p, s.cells, g);
}

MPM_HD Vec3 rest_at(const RenderParams& p, const Scene& s, Vec3 g, float& damp) {
    g.y = fmaxf(g.y, p.floor_row);
    const int i = (int)g.x, j = (int)g.y, k = (int)g.z;
    const float a = g.x - i, b = g.y - j, c = g.z - k;
    Vec3 r = {0, 0, 0};
    float total = 0;
    damp = 0;
    for (int n = 0; n < 8; ++n) {
        const Cell& f = s.cells[i + (n & 1) + (long long)p.nx * (j + ((n >> 1) & 1) + (long long)p.ny * (k + (n >> 2)))];
        const float w = (n & 1 ? a : 1 - a) * (n & 2 ? b : 1 - b) * (n & 4 ? c : 1 - c);
        r = r + f.rest * w;  // rest is stored multiplied by density
        total += f.density * w;
        damp += f.damp * w;
    }
    damp /= fmaxf(total, 1e-12f);
    return r * (1 / fmaxf(total, 1e-12f));
}

// A ray in grid units, clipped to the grid: valid for t in [begin, end].
struct GridRay {
    float o[3], d[3], begin, end;

    MPM_HD GridRay(const RenderParams& p, Vec3 origin, Vec3 dir, float limit) {
        const Vec3 g = (origin - p.origin) * (1 / p.h);
        o[0] = g.x; o[1] = g.y; o[2] = g.z;
        d[0] = dir.x; d[1] = dir.y; d[2] = dir.z;
        const float size[3] = {(float)p.nx - 1, (float)p.ny - 1, (float)p.nz - 1};
        begin = 0;
        end = limit / p.h;
        for (int a = 0; a < 3; ++a) {
            if (fabsf(d[a]) < 1e-9f) {
                if (o[a] < 0 || o[a] > size[a]) end = -1;
                continue;
            }
            const float t0 = -o[a] / d[a], t1 = (size[a] - o[a]) / d[a];
            begin = fmaxf(begin, fminf(t0, t1));
            end = fminf(end, fmaxf(t0, t1));
        }
    }
    MPM_HD Vec3 at(float t) const { return {o[0] + d[0] * t, o[1] + d[1] * t, o[2] + d[2] * t}; }
    // The brick around t, and where the ray leaves it.
    MPM_HD long long brick(const RenderParams& p, float t, float& leave) const {
        const int n[3] = {p.nx, p.ny, p.nz};
        int b[3];
        leave = end;
        for (int a = 0; a < 3; ++a) {
            b[a] = (int)fminf(fmaxf(o[a] + d[a] * t, 0), (float)n[a] - 1) / BRICK;
            if (fabsf(d[a]) > 1e-9f) leave = fminf(leave, ((b[a] + (d[a] > 0 ? 1 : 0)) * BRICK - o[a]) / d[a]);
        }
        leave = fmaxf(leave, t) + 0.02f;
        return b[0] + (long long)p.bx * (b[1] + (long long)p.by * b[2]);
    }
};

// Distance along the ray to the particle surface, or -1. o and d in meters.
MPM_HD float march(const RenderParams& p, const Scene& s, Vec3 o, Vec3 d, float limit) {
    const GridRay ray(p, o, d, limit);
    float t = ray.begin, last = t;
    while (t < ray.end) {
        float leave;
        if (s.bricks[ray.brick(p, t, leave)] <= p.look.level) {
            last = t;
            t = leave;
            continue;
        }
        const float f = density_at(p, s, ray.at(t));
        if (f > p.look.level) {
            float lo = last, hi = t;
            for (int n = 0; n < 6; ++n) {
                const float mid = 0.5f * (lo + hi);
                if (density_at(p, s, ray.at(mid)) > p.look.level) hi = mid; else lo = mid;
            }
            return lo * p.h;
        }
        // Small steps near the surface, larger ones in empty space.
        last = t;
        t += f > 0 ? 0.6f : 1.0f;
    }
    return -1;
}

// Distance to a random scattering event in the dust, or -1 (delta tracking,
// with the densest value of each brick as the bound).
MPM_HD float scatter_distance(const RenderParams& p, const Scene& s, Vec3 o, Vec3 d, float limit, Random& rng) {
    if (!s.haze) return -1;
    const GridRay ray(p, o, d, limit);
    for (float t = ray.begin; t < ray.end;) {
        float leave;
        const float bound = s.haze_bricks[ray.brick(p, t, leave)] * p.h;
        if (bound > 0)
            while ((t -= logf(1 - rng.next()) / bound) < fminf(leave, ray.end))
                if (rng.next() * bound < lookup(p, s.haze, ray.at(t)) * p.h) return t * p.h;
        t = leave;
    }
    return -1;
}

// Share of light that gets through the dust (ratio tracking).
MPM_HD float transmittance(const RenderParams& p, const Scene& s, Vec3 o, Vec3 d, Random& rng) {
    if (!s.haze) return 1;
    const GridRay ray(p, o, d, 1e9f);
    float through = 1;
    for (float t = ray.begin; t < ray.end;) {
        float leave;
        const float bound = s.haze_bricks[ray.brick(p, t, leave)] * p.h;
        if (bound > 0)
            while ((t -= logf(1 - rng.next()) / bound) < fminf(leave, ray.end))
                through *= 1 - lookup(p, s.haze, ray.at(t)) * p.h / bound;
        t = leave;
    }
    return through;
}

constexpr float WATER_LEVEL = 0.35f;

// Reaches down to the floor for the same reason as density_at().
MPM_HD float water_at(const RenderParams& p, const Scene& s, Vec3 g) {
    g.y = fmaxf(g.y, p.floor_row);
    return lookup(p, s.water, g);
}

// Distance to the water surface from outside or inside, or -1.
MPM_HD float march_water(const RenderParams& p, const Scene& s, Vec3 o, Vec3 d, float limit, bool inside) {
    if (!s.water) return -1;
    const GridRay ray(p, o, d, limit);
    float t = ray.begin, last = t;
    while (t < ray.end) {
        float leave;
        if (!inside && s.water_bricks[ray.brick(p, t, leave)] <= WATER_LEVEL) {
            last = t;
            t = leave;
            continue;
        }
        if ((water_at(p, s, ray.at(t)) > WATER_LEVEL) != inside) {
            float lo = last, hi = t;
            for (int n = 0; n < 6; ++n) {
                const float mid = 0.5f * (lo + hi);
                if ((water_at(p, s, ray.at(mid)) > WATER_LEVEL) != inside) hi = mid; else lo = mid;
            }
            return lo * p.h;
        }
        last = t;
        t += 0.7f;
    }
    return -1;
}

MPM_HD Vec3 water_normal(const RenderParams& p, const Scene& s, Vec3 x) {
    const Vec3 g = (x - p.origin) * (1 / p.h);
    const float e = 1.5f;
    return normalize({water_at(p, s, g - Vec3{e, 0, 0}) - water_at(p, s, g + Vec3{e, 0, 0}),
                      water_at(p, s, g - Vec3{0, e, 0}) - water_at(p, s, g + Vec3{0, e, 0}),
                      water_at(p, s, g - Vec3{0, 0, e}) - water_at(p, s, g + Vec3{0, 0, e})});
}

// Beer-Lambert loss over `distance` meters, tinted like shallow sea water.
MPM_HD Vec3 water_loss(float distance) {
    return {expf(-1.9f * distance), expf(-0.55f * distance), expf(-0.4f * distance)};
}

struct Hit { float t; Vec3 n, albedo; float gloss, roughness; };

MPM_HD float hit_ball(const RenderParams& p, Vec3 o, Vec3 d) {
    if (p.ball_radius <= 0) return -1;
    const Vec3 c = o - p.ball;
    const float b = dot(c, d), q = b * b - dot(c, c) + p.ball_radius * p.ball_radius;
    if (q < 0) return -1;
    const float t = -b - sqrtf(q);
    return t > 1e-4f ? t : -1;
}

MPM_HD float hit_sphere(const Sphere& s, Vec3 o, Vec3 d) {
    const Vec3 c = o - s.c;
    const float b = dot(c, d), q = b * b - dot(c, c) + s.r * s.r;
    if (q < 0) return -1;
    const float t = -b - sqrtf(q);
    return t > 1e-4f ? t : -1;
}

MPM_HD bool occluded(const RenderParams& p, const Scene& s, Vec3 o, Vec3 d) {
    for (int i = 0; i < p.sphere_count; ++i)
        if (hit_sphere(p.spheres[i], o, d) > 0) return true;
    return hit_ball(p, o, d) > 0 || march(p, s, o, d, 1e9f) >= 0;
}

MPM_HD bool intersect(const RenderParams& p, const Scene& s, Vec3 o, Vec3 d, Hit& hit) {
    hit.t = 1e9f;
    const float plane = d.y < 0 ? -o.y / d.y : -1;
    if (plane > 1e-5f) {
        const Vec3 x = o + d * plane;
        const float v = 0.9f + 0.2f * noise(x * 9) + 0.1f * noise(x * 160);
        hit = {plane, {0, 1, 0}, p.floor * v, 0.03f, 0.45f};
    }
    const float ball = hit_ball(p, o, d);
    if (ball > 0 && ball < hit.t)
        hit = {ball, normalize(o + d * ball - p.ball), {0.02f, 0.10f, 0.13f}, 0.05f, 0.18f};
    for (int i = 0; i < p.sphere_count; ++i) {
        const Sphere& b = p.spheres[i];
        const float at = hit_sphere(b, o, d);
        if (at <= 0 || at >= hit.t) continue;
        const Vec3 n = normalize(o + d * at - b.c), local = mul_t(b.R, n);
        const bool dark = ((local.x > 0) != (local.y > 0)) != (local.z > 0);
        hit = {at, n, b.albedo * (dark ? 0.45f : 1.0f), 0.05f, 0.22f};
    }
    const float t = march(p, s, o, d, hit.t);
    if (t >= 0) {
        const Look& l = p.look;
        const Vec3 g = (o + d * t - p.origin) * (1 / p.h);
        Vec3 n = {density_at(p, s, g - Vec3{1, 0, 0}) - density_at(p, s, g + Vec3{1, 0, 0}),
                  density_at(p, s, g - Vec3{0, 1, 0}) - density_at(p, s, g + Vec3{0, 1, 0}),
                  density_at(p, s, g - Vec3{0, 0, 1}) - density_at(p, s, g + Vec3{0, 0, 1})};
        n = normalize(n);
        float damp;
        const Vec3 r = rest_at(p, s, g, damp);
        if (l.bump > 0) {
            const Vec3 q = r * (1 / l.bump_size);
            n = normalize(n + Vec3{noise(q) - 0.5f, noise(q + Vec3{31, 7, 3}) - 0.5f, noise(q + Vec3{5, 53, 17}) - 0.5f} * (2 * l.bump));
        }
        if (dot(n, d) > 0) n = normalize(n - d * (1.05f * dot(n, d)));
        const Vec3 c = r * (1 / l.grain);
        const float v = 1 + l.speckle * (2 * hash3((int)floorf(c.x), (int)floorf(c.y), (int)floorf(c.z)) - 1) +
                        0.5f * l.speckle * (noise(r * 25) - 0.5f);
        // Water in the pores darkens sand, and a film makes it shine.
        const float film = clamp01((damp - 0.5f) * 2);
        hit = {t, n, l.albedo * (v * (1 - 0.55f * clamp01(damp * 1.3f))), l.gloss + 0.03f * film,
               l.roughness + (0.3f - l.roughness) * film};
    }
    return hit.t < 1e8f;
}

MPM_HD Vec3 sun_direction() { return normalize({-0.55f, 0.72f, 0.42f}); }

MPM_HD Vec3 sky(Vec3 d) {
    const float t = clamp01(d.y * 1.4f + 0.12f);
    const Vec3 base = mix({0.50f, 0.54f, 0.60f}, {0.20f, 0.29f, 0.45f}, t);
    // A large soft box behind the camera fills the shadows.
    const float box = clamp01((dot(d, normalize({0.7f, 0.5f, 0.6f})) - 0.80f) * 8);
    return base * 0.85f + Vec3{1.3f, 1.25f, 1.15f} * box;
}

MPM_HD void basis(Vec3 n, Vec3& a, Vec3& b) {
    a = normalize(fabsf(n.x) > 0.7f ? cross(n, {0, 1, 0}) : cross(n, {1, 0, 0}));
    b = cross(n, a);
}

// GGX distribution times visibility, without Fresnel.
MPM_HD float ggx(Vec3 n, Vec3 v, Vec3 l, float roughness) {
    const float nv = dot(n, v), nl = dot(n, l);
    if (nv <= 0 || nl <= 0) return 0;
    const float nh = dot(n, normalize(v + l)), a2 = roughness * roughness * roughness * roughness;
    const float q = nh * nh * (a2 - 1) + 1;
    const float dterm = a2 / (PI * q * q);
    return dterm / fmaxf(2 * (nl * sqrtf(nv * nv * (1 - a2) + a2) + nv * sqrtf(nl * nl * (1 - a2) + a2)), 1e-6f);
}

MPM_HD float fresnel(float f0, float c) { return f0 + (1 - f0) * powf(clamp01(1 - c), 5); }

// What the camera sees first. The denoiser uses it to keep edges and texture.
struct Guide { Vec3 albedo, normal; float depth; };

MPM_HD Vec3 trace(const RenderParams& p, const Scene& s, int px, int py, int sample, Guide& guide) {
    guide = {{1, 1, 1}, {0, 0, 0}, 100};
    Random rng{hash((unsigned)(px + py * p.width) ^ hash((unsigned)sample ^ hash((unsigned)p.frame + 77u)))};
    const float u = (px + rng.next()) / p.width * 2 - 1, v = 1 - (py + rng.next()) / p.height * 2;
    Vec3 d = p.forward + p.right * u + p.up * v;
    const Vec3 focus = p.eye + d * p.focus;
    const float lr = p.aperture * sqrtf(rng.next()), la = 2 * PI * rng.next();
    Vec3 o = p.eye + normalize(p.right) * (lr * cosf(la)) + normalize(p.up) * (lr * sinf(la));
    d = normalize(focus - o);

    const Vec3 sun = sun_direction(), sun_color = Vec3{1.0f, 0.90f, 0.76f} * 3.4f;
    Vec3 light = {0, 0, 0}, weight = {1, 1, 1};
    bool first = true;
    bool inside = s.water && water_at(p, s, (o - p.origin) * (1 / p.h)) > WATER_LEVEL;
    int crossings = 0;
    for (int bounce = 0; bounce < 5; ++bounce) {
        Hit h;
        const bool solid = intersect(p, s, o, d, h);
        if (first && solid) guide = {h.albedo, h.n, h.t};
        first = false;
        const float dust = scatter_distance(p, s, o, d, h.t, rng);
        if (dust >= 0) {
            // Dust scatters mostly forward (Henyey-Greenstein).
            const float k = 0.45f;
            o = o + d * dust;
            weight = mulv(weight, p.haze_albedo);
            if (!occluded(p, s, o, sun)) {
                const float q = 1 + k * k - 2 * k * dot(d, sun);
                const float phase = (1 - k * k) / (4 * PI * q * sqrtf(q));
                light = light + mulv(weight, sun_color) * (PI * phase * transmittance(p, s, o, sun, rng));
            }
            const float m = (1 - k * k) / (1 - k + 2 * k * rng.next());
            const float c = (1 + k * k - m * m) / (2 * k), r = sqrtf(fmaxf(1 - c * c, 0)), turn = 2 * PI * rng.next();
            Vec3 a, b;
            basis(d, a, b);
            d = normalize(a * (r * cosf(turn)) + b * (r * sinf(turn)) + d * c);
            continue;
        }
        const float surface = march_water(p, s, o, d, h.t, inside);
        if (inside) weight = mulv(weight, water_loss(surface >= 0 ? surface : fminf(h.t, 3.0f)));
        if (surface >= 0) {
            // Smooth interface: reflect or refract by the Fresnel share.
            if (++crossings > 12) return light;
            const Vec3 x = o + d * surface;
            Vec3 n = water_normal(p, s, x);
            if (inside) n = n * -1.0f;
            float c = -dot(n, d);
            if (c < 0.02f) { n = normalize(n - d * (0.02f - c)); c = fmaxf(-dot(n, d), 0.02f); }
            const float eta = inside ? 1.33f : 1 / 1.33f, k = 1 - eta * eta * (1 - c * c);
            const float ct = k > 0 ? sqrtf(k) : 0;
            const float f = k > 0 ? fresnel(0.02f, inside ? ct : c) : 1.0f;
            // The sun glints off the outside; a slightly rough surface spreads it.
            if (!inside) {
                const float glint = dot(n, sun) > 0 ? PI * ggx(n, d * -1.0f, sun, 0.16f) * fresnel(0.02f, dot(normalize(sun - d), d * -1.0f)) : 0;
                if (glint > 0 && !occluded(p, s, x + n * p.h, sun))
                    light = light + mulv(weight, sun_color) * (fminf(glint, 4.0f) * dot(n, sun));
            }
            if (rng.next() < f) {
                d = normalize(d + n * (2 * c));
                o = x + n * (0.6f * p.h);
            } else {
                d = normalize(d * eta + n * (eta * c - ct));
                o = x - n * (0.6f * p.h);
                inside = !inside;
            }
            o.y = fmaxf(o.y, 1e-4f);  // a thin film must not push the ray through the floor
            --bounce;  // clear water does not use up a bounce
            continue;
        }
        if (!solid) return light + mulv(weight, sky(d));
        // The floor fades into the backdrop, which hides its far edge.
        if (bounce == 0 && crossings == 0) {
            const Vec3 x = o + d * h.t;
            const float far = clamp01((sqrtf((x.x - 1) * (x.x - 1) + (x.z - 1) * (x.z - 1)) - 1.6f) / 3.5f);
            light = light + sky(d) * far;
            weight = weight * (1 - far);
        }
        o = o + d * h.t + h.n * (0.35f * p.h);
        const Vec3 view = d * -1.0f;
        const float f = fresnel(h.gloss, dot(h.n, view));

        // Sun with a soft edge, sampled directly.
        Vec3 a, b;
        basis(sun, a, b);
        const float sr = 0.035f * sqrtf(rng.next()), sa = 2 * PI * rng.next();
        const Vec3 l = normalize(sun + a * (sr * cosf(sa)) + b * (sr * sinf(sa)));
        const float nl = dot(h.n, l);
        if (nl > 0 && !occluded(p, s, o, l)) {
            const Vec3 half = normalize(l + view);
            const float spec = PI * ggx(h.n, view, l, h.roughness) * fresnel(h.gloss, dot(half, view));
            const Vec3 bsdf = h.albedo * (1 - f) + Vec3{spec, spec, spec};
            // Sunlight crosses water in a straight line, so there are no caustics.
            Vec3 filter = {1, 1, 1};
            if (inside) {
                const float up = march_water(p, s, o, l, 2.0f, true);
                filter = water_loss(up >= 0 ? up : 0.0f) * 0.93f;
            }
            light = light + mulv(mulv(weight, filter), mulv(bsdf, sun_color)) * (nl * transmittance(p, s, o, l, rng));

        }

        // Continue along the coat reflection or a cosine-weighted diffuse bounce.
        const float r1 = rng.next(), r2 = 2 * PI * rng.next();
        basis(h.n, a, b);
        const float pick = fminf(fmaxf(f, h.gloss > 0 ? 0.1f : 0.0f), 0.9f);
        if (rng.next() < pick) {
            const float a2 = h.roughness * h.roughness * h.roughness * h.roughness;
            const float c = sqrtf((1 - r1) / (1 + (a2 - 1) * r1)), q = sqrtf(fmaxf(1 - c * c, 0));
            const Vec3 m = a * (q * cosf(r2)) + b * (q * sinf(r2)) + h.n * c;
            d = m * (2 * dot(view, m)) - view;
            if (dot(d, h.n) <= 0) return light;
            weight = weight * (fresnel(h.gloss, dot(view, m)) / pick);
        } else {
            const float q = sqrtf(r1);
            d = normalize(a * (q * cosf(r2)) + b * (q * sinf(r2)) + h.n * sqrtf(1 - r1));
            weight = mulv(weight, h.albedo) * ((1 - f) / (1 - pick));
        }
        const float keep = fminf(fmaxf(weight.x, fmaxf(weight.y, weight.z)), 0.95f);
        if (bounce >= 2) {
            if (rng.next() >= keep) return light;
            weight = weight * (1 / keep);
        }
    }
    return light;
}

// Sums over samples until resolve() divides them.
struct Pixel { Vec3 light, albedo, normal; float depth, square; };

MPM_HD float luminance(Vec3 c) { return 0.2126f * c.x + 0.7152f * c.y + 0.0722f * c.z; }

// Adds samples first..first+count-1. Each one is limited so that rare bright
// paths do not leave white dots.
MPM_HD void sample_pixel(const RenderParams& p, const Scene& s, int px, int py, int first, int count, Pixel& out) {
    for (int i = first; i < first + count; ++i) {
        Guide g;
        Vec3 c = trace(p, s, px, py, i, g);
        const float m = fmaxf(c.x, fmaxf(c.y, c.z));
        if (!(m < 1e9f)) c = {0, 0, 0};
        else if (m > 8) c = c * (8 / m);
        out.light = out.light + c;
        out.albedo = out.albedo + g.albedo;
        out.normal = out.normal + g.normal;
        out.depth += g.depth;
        const float l = luminance(c);
        out.square += l * l;
    }
}

// Lighting without surface color, plus the variance of its mean.
struct Filtered { Vec3 light; float variance; };

MPM_HD Vec3 demodulator(Vec3 albedo) { return {albedo.x + 0.02f, albedo.y + 0.02f, albedo.z + 0.02f}; }

MPM_HD Filtered resolve(Pixel& q, int samples) {
    const float inv = 1.0f / samples;
    q.light = q.light * inv;
    q.albedo = q.albedo * inv;
    q.normal = q.normal * inv;
    q.depth *= inv;
    const float l = luminance(q.light), a = luminance(demodulator(q.albedo));
    const float variance = fmaxf(q.square * inv - l * l, 0) / (samples > 1 ? samples - 1 : 1);
    const Vec3 d = demodulator(q.albedo);
    return {{q.light.x / d.x, q.light.y / d.y, q.light.z / d.z}, variance / (a * a)};
}

// One level of an edge-aware a-trous wavelet (Dammertz et al. 2010), guided by
// normal, depth and variance as in SVGF. Pixels are `stride` apart.
MPM_HD Filtered atrous(const RenderParams& p, const Pixel* guide, const Filtered* in, int px, int py, int stride) {
    const long long center = px + (long long)p.width * py;
    const Pixel& g = guide[center];
    const Filtered& c = in[center];
    // The variance estimate is noisy itself, so take it from a small blur.
    float variance = 0, total = 0;
    for (int y = -1; y <= 1; ++y)
        for (int x = -1; x <= 1; ++x) {
            const int qx = px + x, qy = py + y;
            if (qx < 0 || qy < 0 || qx >= p.width || qy >= p.height) continue;
            const float w = (x ? 0.5f : 1.0f) * (y ? 0.5f : 1.0f);
            variance += w * in[qx + (long long)p.width * qy].variance;
            total += w;
        }
    const float tolerance = 3 * sqrtf(variance / total) + 1e-3f, l = luminance(c.light);
    const float kernel[3] = {0.375f, 0.25f, 0.0625f};
    Vec3 light = {0, 0, 0};
    float weight = 0, spread = 0;
    for (int y = -2; y <= 2; ++y)
        for (int x = -2; x <= 2; ++x) {
            const int qx = px + x * stride, qy = py + y * stride;
            if (qx < 0 || qy < 0 || qx >= p.width || qy >= p.height) continue;
            const long long q = qx + (long long)p.width * qy;
            const Vec3 dn = guide[q].normal - g.normal;
            const float cost = dot(dn, dn) / 0.06f + fabsf(guide[q].depth - g.depth) / (0.015f * g.depth * stride) +
                               fabsf(luminance(in[q].light) - l) / tolerance;
            const float w = kernel[x < 0 ? -x : x] * kernel[y < 0 ? -y : y] * expf(-cost);
            light = light + in[q].light * w;
            weight += w;
            spread += w * w * in[q].variance;
        }
    return {light * (1 / weight), spread / (weight * weight)};
}

constexpr int DENOISE_LEVELS = 4;

}  // namespace mpm
