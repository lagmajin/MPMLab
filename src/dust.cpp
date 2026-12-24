#include "mpmlab/dust.h"

#include <algorithm>
#include <cmath>

namespace mpm {
namespace {

constexpr float SPECK_AREA = 2.5e-5f;  // optical cross-section of one speck, m^2
constexpr float CONTACT = 0.05f;         // m
constexpr size_t MAX_SPECKS = 60000;

Vec3 vector_noise(Vec3 p) {
    return {noise(p), noise(p + Vec3{19.1f, 7.7f, 3.3f}), noise(p + Vec3{5.9f, 31.3f, 11.7f})};
}

// Divergence-free turbulence: the curl of a noise field.
Vec3 curl_noise(Vec3 p) {
    const float e = 0.1f;
    const Vec3 x = vector_noise(p + Vec3{e, 0, 0}) - vector_noise(p - Vec3{e, 0, 0});
    const Vec3 y = vector_noise(p + Vec3{0, e, 0}) - vector_noise(p - Vec3{0, e, 0});
    const Vec3 z = vector_noise(p + Vec3{0, 0, e}) - vector_noise(p - Vec3{0, 0, e});
    return Vec3{y.z - z.y, z.x - x.z, x.y - y.x} * (0.5f / e);
}

}  // namespace

void Dust::update(const Params& p, const Particles& q, double time, float dt, Vec3 ball, float ball_radius) {
    points_.clear();
    if (look_.amount <= 0) return;
    auto uniform = [this] { return (float)(random_() >> 8) / 16777216.0f; };
    auto spread = [&] { return Vec3{uniform() - 0.5f, uniform() - 0.5f, uniform() - 0.5f} * 2.0f; };

    if (before_.size() == q.size() && dt > 0) {
        // Particles per 2 dx cell show how deep a particle is buried and which
        // way is out.
        const float cell = 2 * p.dx;
        const int nx = (int)(p.size.x / cell) + 3, ny = (int)(p.size.y / cell) + 3, nz = (int)(p.size.z / cell) + 3;
        auto index = [&](Vec3 x, int a, int b, int c) {
            return (size_t)((int)(x.x / cell) + a) + (size_t)nx * ((size_t)((int)(x.y / cell) + b) + (size_t)ny * (size_t)((int)(x.z / cell) + c));
        };
        auto inside = [&](Vec3 x) {
            return x.x >= 0 && x.y >= 0 && x.z >= 0 && x.x <= p.size.x && x.y <= p.size.y && x.z <= p.size.z;
        };
        std::vector<int> count((size_t)nx * ny * nz, 0);  // shifted by one cell
        for (Vec3 x : q.x) ++count[index(x, 1, 1, 1)];
        struct Source { size_t i; float expected, strength; Vec3 out; };
        std::vector<Source> sources;
        float wanted = 0;
        for (size_t i = 0; i < q.size(); ++i) {
            // Dust comes from where material strikes something, and from where it
            // tears. A block that merely slows down as a whole sheds nothing.
            const float gap = std::min(q.x[i].y, ball_radius > 0 ? length(q.x[i] - ball) - ball_radius : 1e9f);
            float strength = 0;
            if (gap < CONTACT) {
                const float hit = length(q.v[i] - before_[i] - p.gravity * dt);  // speed lost to contact
                strength = std::max(0.0f, hit - 0.3f) + 0.3f * std::max(0.0f, length(q.v[i]) - 0.7f);
            }
            const Mat3& C = q.C[i];
            float rate = 0;
            for (int a = 0; a < 3; ++a)
                for (int b = 0; b < 3; ++b) rate += 0.25f * (C.m[a][b] + C.m[b][a]) * (C.m[a][b] + C.m[b][a]);
            strength += look_.tear * std::min(1.0f, std::max(0.0f, std::sqrt(rate) * 0.02f - 0.25f));
            if (strength <= 0) continue;
            int total = 0;
            Vec3 inward = {0, 0, 0};
            for (int c = 0; c < 3; ++c)
                for (int b = 0; b < 3; ++b)
                    for (int a = 0; a < 3; ++a) {
                        const int n = count[index(q.x[i], a, b, c)];
                        total += n;
                        inward = inward + Vec3{a - 1.0f, b - 1.0f, c - 1.0f} * (float)n;
                    }
            if (total > 27 * 64 * 0.6f) continue;
            // Each surface particle stands for about dx^2 / 4 of surface.
            const float expected = look_.amount * strength * p.dx * p.dx / 4 / SPECK_AREA;
            const Vec3 out = normalize(inward * -1.0f + Vec3{0, 0.35f * total, 0});
            // Skip cracks and the pocket around the ball: what is thrown up there
            // stays hidden.
            bool open = expected > 0;
            for (int n = 1; open && n <= 4; ++n) {
                const Vec3 x = q.x[i] + out * std::max(0.04f * n, n * cell);
                open = !inside(x) || count[index(x, 1, 1, 1)] == 0;
                open = open && (ball_radius <= 0 || length(x - ball) > ball_radius);
            }
            if (!open) continue;
            sources.push_back({i, expected, strength, out});
            wanted += expected;
        }
        // When there is more dust than specks left, thin it evenly and make
        // each speck denser instead.
        const size_t room = MAX_SPECKS - std::min(MAX_SPECKS, specks_.size());
        const float keep = wanted > 0.3f * room ? 0.3f * room / wanted : 1.0f;
        for (const Source& f : sources)
            for (float n = f.expected * keep + uniform(); n >= 1 && specks_.size() < MAX_SPECKS; n -= 1)
                specks_.push_back({q.x[f.i] + spread() * p.dx,
                                   q.v[f.i] * 1.1f + f.out * (1.1f * f.strength * uniform()) +
                                       spread() * (0.35f * f.strength), 0, SPECK_AREA / keep});
        // Specks that the material has rolled over are gone.
        specks_.erase(std::remove_if(specks_.begin(), specks_.end(), [&](const Speck& s) {
            return inside(s.x) && count[index(s.x, 1, 1, 1)] > 32;
        }), specks_.end());
    }
    before_ = q.v;

    const int steps = std::max(1, (int)std::ceil(dt / 0.01f));
    const float h = dt / steps, follow = 1 - std::exp(-h / look_.drag);
    for (Speck& s : specks_) {
        for (int n = 0; n < steps; ++n) {
            const Vec3 at = s.x + Vec3{0, (float)(-0.2 * time), 0};
            Vec3 air = curl_noise(at * 5) * 0.12f + curl_noise(at * 14) * 0.05f;
            air.y -= look_.settle;
            s.v = mix(s.v, air, follow);
            s.x = s.x + s.v * h;
            if (s.x.y < 0.004f) { s.x.y = 0.004f; s.v.y = std::max(0.0f, s.v.y); }
            const Vec3 r = s.x - ball;
            const float d = length(r);
            if (ball_radius > 0 && d < ball_radius) s.x = ball + r * (ball_radius / std::max(d, 1e-6f));
        }
        s.age += dt;
    }
    specks_.erase(std::remove_if(specks_.begin(), specks_.end(),
                                 [&](const Speck& s) { return s.age >= look_.life; }), specks_.end());
    for (const Speck& s : specks_) {
        // A speck stands for a puff that widens and fades.
        const float t = s.age / look_.life;
        points_.push_back({s.x, 0.014f + 0.05f * std::sqrt(t), s.area * (1 - t) * (1 - t)});
    }
}

}  // namespace mpm
