#include "mpmlab/solver.h"
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <fstream>
#include <random>
#include <stdexcept>
using namespace mpm;
using Clock = std::chrono::steady_clock;

// Repeat the mirrored beach footprint with the same displacement history.
static int run(const char *name, Material mat, int stride, int kick, bool pairs = false, int capture = 0) {
    const float dx = .004f * stride;
    auto p = make_params({.4f, .18f, .32f}, dx, mat);
    p.wall_friction = .72f;
    Collider c;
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
        return 2;
    c.motion = {{0, {.20f, .119f, .16f}, {0, 0, 0, 1}},   {.25, {.20f, .056f, .16f}, {0, 0, 0, 1}},
                {.46, {.20f, .032f, .16f}, {0, 0, 0, 1}}, {.65, {.20f, .032f, .16f}, {0, 0, 0, 1}},
                {.84, {.20f, .065f, .16f}, {0, 0, 0, 1}}, {1.1, {.20f, .165f, .16f}, {0, 0, 0, 1}}};
    Particles q;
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
    auto solver = make_cuda_solver(p);
    solver->set_colliders({c});
    solver->upload(q);
    if (mat.model == SAND) {
        std::vector<float> damp(q.size());
        for (size_t i = 0; i < q.size(); ++i)
            damp[i] = q.x[i].y < .044f ? 1.f : .48f;
        solver->set_coupling({}, damp);
    }
    auto initial = q.x;
    int steps = 0;
    double solve = 0;
    std::ofstream fields;
    if (pairs) {
        fields.open(std::string("build/") + name + std::to_string(stride * 4) + ".bin", std::ios::binary);
        fields.exceptions(std::ios::badbit | std::ios::failbit);
    }
    if (capture) {
        fields.open(std::string("build/") + name + ".surface", std::ios::binary);
        fields.exceptions(std::ios::badbit | std::ios::failbit);
    }
    auto start = Clock::now();
    for (int f = 0; f <= 39; ++f) {
        auto t = Clock::now();
        int samples = capture && f >= 19 && f <= 24 ? 8 : 1;
        for (int sub = 1; sub <= samples; ++sub) {
            double time = (f - 1 + double(sub) / samples) / 30.;
            if (f)
                steps += solver->advance(time - 1. / (30 * samples), 1. / (30 * samples));
            solver->download(q);
            if (capture) {
                struct Column {
                    Vec3 x, v;
                    float compression, strain;
                };
                Column col[2000] = {};
                for (size_t k = 0; k < q.size(); ++k) {
                    auto x = q.x[k];
                    auto &r = col[std::clamp(int(x.x * 125), 0, 49) + 50 * std::clamp(int(x.z * 125), 0, 39)];
                    if (x.y <= r.x.y)
                        continue;
                    auto &a = q.C[k].m;
                    float rate = 0;
                    for (int i = 0; i < 3; i++)
                        for (int j = 0; j < 3; j++) {
                            float d = .5f * (a[i][j] + a[j][i]);
                            rate += d * d;
                        }
                    r = {x, q.v[k], -q.state[k], sqrtf(rate)};
                }
                static_assert(sizeof(Column) == 32);
                fields.write((char *)&time, sizeof(time));
                fields.write((char *)col, sizeof(col));
            }
        }
        solve += std::chrono::duration<double>(Clock::now() - t).count();
        if (pairs) {
            // Native raster. One height and one mean plastic state per column.
            int nx = 100 / stride, nz = 80 / stride;
            std::vector<float> height(nx * nz), plastic(nx * nz);
            std::vector<int> samples(nx * nz);
            for (size_t i = 0; i < q.size(); ++i) {
                auto a = q.x[i];
                if (!std::isfinite(a.x + a.y + a.z + q.state[i]))
                    throw std::runtime_error("nonfinite");
                int k = std::clamp(int(a.x / dx), 0, nx - 1) + nx * std::clamp(int(a.z / dx), 0, nz - 1);
                height[k] = std::max(height[k], 1000 * a.y);
                plastic[k] -= q.state[i];
                ++samples[k];
            }
            for (int k = 0; k < nx * nz; ++k)
                plastic[k] /= std::max(1, samples[k]);
            for (auto data : {&height, &plastic})
                fields.write((char *)data->data(), nx * nz * sizeof(float));
            fields.flush();
            if (f == 39) {
                printf("%s,%d,%zu,%d,%.6f,%.6f\n", name, stride * 4, q.size(), steps, solve,
                       std::chrono::duration<double>(Clock::now() - start).count());
                fflush(stdout);
            }
            continue;
        }
        // Heights on 8 mm tiles. Reference strips outside the sole.
        float top[40][50] = {};
        double jp = 0, h = 0;
        int n = 0, raised = 0, detached = 0, saturated = 0, flying = 0;
        float ymax = 0;
        int count[40][24][50] = {};
        for (size_t i = 0; i < q.size(); ++i) {
            auto a = q.x[i], b = initial[i];
            if (!std::isfinite(a.x + a.y + a.z + q.state[i] + q.v[i].y))
                throw std::runtime_error("nonfinite");
            int x = std::clamp(int(a.x * 125), 0, 49), z = std::clamp(int(a.z * 125), 0, 39);
            ++count[z][std::clamp(int(a.y * 125), 0, 23)][x];
            top[z][x] = std::max(top[z][x], a.y);
            ymax = std::max(ymax, a.y);
            if (std::hypot(b.x - (capture == 2 ? .112f : .1252f), b.z - .16f) < .016f) {
                ++n;
                if (mat.model == SNOW) {
                    jp += q.state[i];
                    saturated += -mat.hardening * q.state[i] >= 1.5f;
                    h += snow_hardening(mat, q.state[i]);
                }
            }
        }
        // Flood from the floor through occupied tiles (26-neighbour).
        struct Tile {
            int x, y, z;
        };
        std::vector<Tile> todo;
        auto visit = [&](int x, int y, int z) {
            if (x >= 0 && x < 50 && y >= 0 && y < 24 && z >= 0 && z < 40 && count[z][y][x] > 0) {
                count[z][y][x] *= -1;
                todo.push_back({x, y, z});
            }
        };
        for (int z = 0; z < 40; ++z)
            for (int x = 0; x < 50; ++x)
                visit(x, 0, z);
        for (size_t k = 0; k < todo.size(); ++k) {
            auto a = todo[k];
            for (int i = -1; i <= 1; ++i)
                for (int j = -1; j <= 1; ++j)
                    for (int l = -1; l <= 1; ++l)
                        visit(a.x + i, a.y + j, a.z + l);
        }
        double ref = 0, heel = 0;
        int nr = 0, nh = 0;
        for (int z = 0; z < 40; ++z)
            for (int x = 0; x < 50; ++x) {
                if (z < 5 || z >= 35) {
                    ref += top[z][x];
                    ++nr;
                }
                if (std::hypot(8 * x + 4 - (capture == 2 ? 112. : 125.2), 8 * z + 4 - 160) < 16) {
                    heel += top[z][x];
                    ++nh;
                }
                for (int y = 7; y < 24; ++y) {
                    raised += std::abs(count[z][y][x]);
                    detached += std::max(0, count[z][y][x]);
                }
            }
        int clear = 0;
        const auto foot = c.view((f - 1) / 30., 1. / 30.);
        for (size_t i = 0; i < q.size(); ++i) {
            auto a = q.x[i];
            if (a.y >= .056f && q.v[i].y > .05f &&
                count[std::clamp(int(a.z * 125), 0, 39)][std::clamp(int(a.y * 125), 0, 23)]
                     [std::clamp(int(a.x * 125), 0, 49)] > 0) {
                ++flying;
                Vec3 normal;
                if (sample(foot, a, normal) > .008f && a.y < .172f && a.x > .008f && a.x < .392f &&
                    a.z > .008f && a.z < .312f)
                    ++clear;
            }
        }
        printf("%s,%d,%d,%d,%zu,%d,%.5f,%.5f,%.4f,%.4f,%.4f,%.4f,%d,%d,%.4f,%.3f,%d,%d\n", name, kick,
               stride * 4, f, q.size(), steps, solve,
               std::chrono::duration<double>(Clock::now() - start).count(), 1000 * (ref / nr - heel / nh),
               1000 * ref / nr, -100 * jp / n, h / n, raised, detached, 1000 * ymax, 100. * saturated / n,
               flying, clear);
        fflush(stdout);
    }
    return 0;
}

int main(int argc, char **argv) {
    if (argc == 2 && std::string(argv[1]) == "capture") {
        auto snow = make_snow(35000, .2f, 150);
        return run("train", snow, 2, 2, false, 1) || run("held", snow, 2, 2, false, 2);
    }
    bool pairs = argc == 2 && std::string(argv[1]) == "pairs";
    if (!pairs && (argc > 3 || (argc == 3 && std::string(argv[2]) != "kick") ||
                   (argc >= 2 && std::string(argv[1]) != "4" && std::string(argv[1]) != "8")))
        return 1;
    int stride = argc > 1 && std::string(argv[1]) == "4" ? 1 : 2;
    auto sand = make_sand(240000, .27f, 35, 1650);
    sand.cohesion = 550;
    auto fresh = make_snow(35000, .2f, 150);
    auto pack = make_snow(140000, .2f, 400);
    auto wet = make_snow(70000, .2f, 430);
    if (pairs) {
        printf("material,dx_mm,particles,steps,solve_s,total_s\n");
        for (int scale : {4, 2})
            if (run("fresh", fresh, scale, 0, true) || run("packed", pack, scale, 0, true) ||
                run("wet", wet, scale, 0, true))
                return 2;
        return 0;
    }
    printf("material,kick,dx_mm,frame,particles,steps,solve_s,total_s,heel_mm,ref_mm,plastic_pct,h,raised,"
           "detached,max_y_mm,capped_pct,rising_detached,clear_rising\n");
    for (int kick : {0, 1, 2}) {
        if (argc == 3 && kick != 2)
            continue;
        if (run("sand", sand, stride, kick) || run("fresh", fresh, stride, kick) ||
            run("packed", pack, stride, kick) || run("wet", wet, stride, kick))
            return 2;
    }
    if (argc == 3)
        return 0;
    fresh.hardening = 0;
    return run("no_hardening", fresh, stride, 0);
}
