#pragma once
#include "foot_scene.h"
#include <algorithm>
#include <chrono>
#include <climits>
#include <cstdio>
namespace mpm {
using Clock = std::chrono::steady_clock;
struct Column {
    Vec3 x, v;
    float compaction, rate;
};
struct Frame {
    double t;
    Column col[2000];
};
static int tile(Vec3 x) { return std::clamp(int(x.x * 125), 0, 49) + 50 * std::clamp(int(x.z * 125), 0, 39); }

// One entry per surface column. SI impulses on the bed, opposite to the airborne phase.
struct Transfer {
    double mass = 0, p[3] = {};
    void add(double m, Vec3 v) {
        mass += m;
        p[0] += m * v.x;
        p[1] += m * v.y;
        p[2] += m * v.z;
    }
};
struct SnowBed {
    Params params;
    Collider foot;
    Particles q;
    std::unique_ptr<Solver> solver;
    std::vector<float> scale;
    int owner[2000];
    Transfer flux[2000];
    int steps = 0;
    double residualM = 0, residualP = 0, impulse = 0, solve = 0;
    int shape, variant;
    bool schedule;
    SnowBed(int shape, int variant, bool schedule = false)
        : shape(shape), variant(variant), schedule(schedule) {
        foot_scene(make_snow(35000, .2f, 150), 2, 2, shape, params, foot, q);
        solver = make_cuda_solver(params);
        solver->snow_fast_path(variant >= 2);
        if (schedule)
            solver->snow_schedule((variant - 2) & 1, (variant - 2) & 2);
        solver->set_colliders({foot});
        solver->upload(q);
        scale.assign(q.size(), 1);
    }
    void advance(Frame &b, double start) {
        auto t = Clock::now();
        if (b.t > start)
            steps += solver->advance(start, b.t - start);
        solver->download(q);
        solve += std::chrono::duration<double>(Clock::now() - t).count();
        std::fill_n(owner, 2000, -1);
        for (int j = 0; j < int(q.size()); ++j) {
            Vec3 x = q.x[j];
            if (!std::isfinite(x.x + x.y + x.z + q.state[j]))
                throw std::runtime_error("invalid MPM state");
            int i = tile(x);
            if (owner[i] < 0 || x.y > b.col[i].x.y) {
                owner[i] = j;
                auto &a = q.C[j].m;
                float rate = 0;
                for (int u = 0; u < 3; ++u)
                    for (int v = 0; v < 3; ++v) {
                        float d = .5f * (a[u][v] + a[v][u]);
                        rate += d * d;
                    }
                b.col[i] = {x, q.v[j], -q.state[j], sqrtf(rate)};
            }
        }
    }
    void transfer(int i, double mass_per_area, Vec3 v) {
        if (!variant)
            return;
        if (owner[i] < 0) {
            int nearest = -1, dist = INT_MAX;
            for (int j = 0; j < 2000; ++j)
                if (owner[j] >= 0) {
                    int x = j % 50 - i % 50, z = j / 50 - i / 50;
                    if (x * x + z * z < dist) {
                        dist = x * x + z * z;
                        nearest = j;
                    }
                }
            if (nearest < 0)
                throw std::runtime_error("empty bed");
            i = nearest;
        }
        double m = mass_per_area * .008 * .008;
        flux[i].add(m, v);
        impulse += fabs(m) * length(v);
    }
    void commit() {
        bool changed = false;
        const double m0 = double(params.volume) * params.materials[0].density;
        for (int i = 0; i < 2000; ++i) {
            auto &f = flux[i];
            if (!f.mass && !f.p[0] && !f.p[1] && !f.p[2])
                continue;
            int j = owner[i];
            double old = scale[j] * m0, target = old + f.mass;
            if (!(target > 0))
                throw std::runtime_error("exhausted donor");
            scale[j] = float(target / m0);
            double actual = m0 * scale[j];
            residualM += fabs(actual - target);
            auto mix = [&](float &v, double dp) {
                double p = old * v + dp;
                v = float(p / actual);
                residualP += fabs(actual * v - p);
            };
            mix(q.v[j].x, f.p[0]);
            mix(q.v[j].y, f.p[1]);
            mix(q.v[j].z, f.p[2]);
            changed = true;
            f = {};
        }
        if (changed)
            solver->exchange(scale, q.v);
    }
    void report(const Frame &b, double total, double emitted, double landed, int peak) {
        double heel = 0, edge = 0;
        int n = 0;
        for (int i = 0; i < 2000; ++i) {
            double h = b.col[i].x.y * 1000.;
            if (i / 50 < 5 || i / 50 >= 35)
                edge += h;
            if (std::hypot(8 * (i % 50) + 4 - (shape == 2 ? 112. : 125.2), 8 * (i / 50) + 4 - 160) < 16) {
                heel += h;
                ++n;
            }
        }
        printf("%d,%d,%d,%.6f,%.6f,%.6f,%.6f,%.6f,%d,%.9g,%.9g,%.9g\n", shape, variant, steps, solve, total,
               edge / 500 - heel / n, 64 * emitted, 64 * landed, peak, residualM * 1e6, residualP, impulse);
        if (schedule) {
            auto info = solver->schedule_stats();
            fprintf(stderr, "%d,%d,%lld,%lld,%lld,%lld\n", shape, variant, info.batches, info.active_sum,
                    info.inserted, info.removed);
            fflush(stderr);
        }
        fflush(stdout);
        if (variant && (residualM > 1e-3 * 64e-6 * emitted || residualP > 1e-3 * impulse || impulse <= 0))
            throw std::runtime_error("exchange residual");
    }
};

} // namespace mpm
