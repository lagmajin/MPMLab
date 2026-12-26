#include "mpmlab/powder.h"
#include "snow_bed.h"
#include <algorithm>
#include <chrono>
#include <cstdio>
#include <fstream>
#include <random>
#include <stdexcept>
using namespace mpm;
struct Packet {
    Flake f;
    int key, born;
    float mass, d;
    std::mt19937 rng;
};

static void simulate(std::vector<Frame> &frames, const Collider &foot, std::string name, int mode,
                     SnowBed *bed = nullptr) {
    bool sparse = mode == 1;
    const int hz = mode == 7 ? 1920 : 960;
    int rays = sparse ? 1 : 8;
    std::ofstream out;
    if (!bed && mode <= 1) {
        out.open("build/" + name + (sparse ? ".low" : ".high"), std::ios::binary);
        out.exceptions(std::ios::badbit | std::ios::failbit);
    }
    Skin skin[2000];
    float landing[2000] = {}, bound[2000] = {};
    std::vector<Packet> air;
    int events = 0, peak = 0;
    double emitted = 0, landed = 0, escaped = 0, maximum = 0;
    auto start = Clock::now();
    std::ofstream children;
    if (bed) {
        children.open("build/" + name + ".flakes", std::ios::binary);
        children.exceptions(std::ios::badbit | std::ios::failbit);
        bed->advance(frames[0], 0);
    }
    for (size_t k = 1; k < frames.size(); ++k) {
        auto &b = frames[k], &a = frames[k - 1];
        if (bed)
            bed->advance(b, a.t);
        float dt = float(b.t - a.t);
        auto collider = foot.view(a.t, dt);
        int sub = int(std::round(dt * hz));
        float h = dt / sub;
        for (int s = 1; s <= sub && !air.empty(); ++s) {
            auto view = foot.view(a.t + (s - 1) * h, h);
            for (size_t j = 0; j < air.size();) {
                auto &p = air[j];
                std::normal_distribution<float> n;
                Vec3 noise = bed && bed->variant == 10 ? wind_sample(p.key, unsigned(k), s)
                                                       : Vec3{n(p.rng), n(p.rng), n(p.rng)};
                p.f.step(h, p.d, noise, mode != 2, mode == 3 ? 0 : .28f);
                auto &x = p.f.x;
                if (x.x < 0 || x.z < 0 || x.x >= .4f || x.z >= .32f || x.y > .18f) {
                    escaped += p.mass;
                } else {
                    Vec3 normal;
                    float gap = sample(view, x, normal);
                    if (gap < 0)
                        p.f.contact(gap, normal, view.v);
                    int i = tile(x);
                    float surface = a.col[i].x.y + (b.col[i].x.y - a.col[i].x.y) * s / sub;
                    if (x.y > surface) {
                        ++j;
                        continue;
                    }
                    if (bed)
                        bed->transfer(i, p.mass, p.f.v);
                    landing[i] += p.mass;
                    landed += p.mass;
                }
                p = air.back();
                air.pop_back();
            }
        }
        for (int i = 0; i < 2000; ++i) {
            auto &c = b.col[i];
            auto &u = skin[i];
            float loss = mode == 6 ? 0 : u.fracture(c.rate, c.compaction, dt);
            if (mode != 4) {
                u.heal(dt, mode != 5);
                float amount = landing[i] * (1 - expf(-dt * (mode == 5 ? 1 : 1 + 5 * u.peak) / .35f));
                landing[i] -= amount;
                bound[i] += amount;
            }
            Vec3 normal;
            float speed = length(c.v);
            if (b.t <= .65 || b.t > .71 || loss <= 0 || speed < .18f || c.x.y > .056f ||
                sample(collider, c.x, normal) < .0005f)
                continue;
            float m = std::min(u.loose, .03f * loss * .5f);
            if (m <= 1e-9f)
                continue;
            u.loose -= m;
            u.missing += m;
            emitted += m;
            ++events;
            for (int ring = 0; ring < 4; ++ring)
                for (int r = 0; r < rays; ++r) {
                    // Stratified equal mass packets. Energy below that of the donor mass.
                    float d = (sparse ? 200.f : 95 + 30.f * r) * 1e-6f;
                    Vec3 v = eject(c.v, ring);
                    int key = (int(k) * 2000 + i) * 4 + ring;
                    if (bed)
                        bed->transfer(i, -m / (4 * rays), v);
                    air.push_back({{c.x + Vec3{0, .0004f, 0}, v, {}},
                                   key,
                                   int(k),
                                   m / (4 * rays),
                                   d,
                                   std::mt19937(unsigned(key * 11 + (sparse ? 9 : r + 1) +
                                                         (mode == 8 ? 1234567 : 0)))});
                }
        }
        if (bed)
            bed->commit();
        int clear = 0;
        for (auto &p : air) {
            Vec3 normal;
            auto x = p.f.x;
            float dist = sample(collider, x, normal);
            if (x.y > .056f && x.y < .172f && x.x > .008f && x.x < .392f && x.z > .008f && x.z < .312f &&
                p.f.v.y > .05f && dist > .008f)
                ++clear;
            if (bed) {
                float age = float(b.t - frames[p.born].t);
                float spread = stokes_spread(age, p.d, dist, x.y - b.col[tile(x)].x.y);
                for (int j = 0; j < 8; ++j) {
                    Vec3 child = x + Vec3{j & 1 ? spread : -spread, j & 2 ? spread : -spread,
                                          j & 4 ? spread : -spread};
                    float record[] = {float(b.t), child.x, child.y, child.z, p.mass * 64e-6f / 8};
                    children.write((char *)record, sizeof(record));
                }
            }
            maximum = std::max(maximum, double(x.y));
            if (!bed && mode <= 1) {
                float data[] = {float(k),
                                float(p.key),
                                p.d,
                                p.mass,
                                x.x,
                                x.y,
                                x.z,
                                p.f.v.x,
                                p.f.v.y,
                                p.f.v.z,
                                float(b.t - frames[p.born].t),
                                dist,
                                b.col[tile(x)].x.y};
                out.write((char *)data, sizeof(data));
            }
        }
        peak = std::max(peak, clear);
    }
    if (!bed && mode <= 1)
        out.flush();
    double deposited = 0, removed = 0;
    double flying = 0, rebond = 0, delta = 0, heel = 0;
    int count = 0;
    for (auto &p : air)
        flying += p.mass;
    for (int i = 0; i < 2000; ++i) {
        deposited += landing[i] + bound[i];
        removed += skin[i].missing;
        if (fabs(skin[i].bond * .03f + skin[i].loose + skin[i].missing - .03f) > 1e-6f)
            throw std::runtime_error("surface mass");
        rebond += bound[i];
        float dh = (bound[i] + landing[i] - skin[i].missing) / 150;
        delta = std::max(delta, double(fabsf(dh)));
        if (std::hypot(8 * (i % 50) + 4 - (name == "held" ? 112. : 125.2), 8 * (i / 50) + 4 - 160) < 16) {
            heel += dh;
            ++count;
        }
    }
    if (fabs(removed - emitted) + fabs(deposited - landed) > 1e-5 * emitted)
        throw std::runtime_error("deposit mass");
    if ((!events && mode != 6) || fabs(emitted - landed - flying - escaped) > 1e-5 * emitted)
        throw std::runtime_error("mass/source");
    if (bed) {
        children.flush();
        bed->report(frames.back(), std::chrono::duration<double>(Clock::now() - start).count(), emitted,
                    landed, peak);
        return;
    }
    // kg/m^2 times 64 mm^2 to mg.
    printf("%s,%d,%d,%d,%.6f,%.6f,%.6f,%.6f,%.6f,%.5f,%.6f,%.6f,%.6f\n", name.c_str(), mode, events, peak,
           64 * emitted, 64 * landed, 64 * rebond, 64 * flying, 64 * escaped, 1000 * maximum, 1000 * delta,
           1000 * heel / count, std::chrono::duration<double>(Clock::now() - start).count());
    fflush(stdout);
}
int main(int argc, char **argv) {
    bool pipeline = argc == 2 && (std::string(argv[1]) == "pipeline" || std::string(argv[1]) == "invert");
    bool schedule =
        pipeline || argc == 2 && (std::string(argv[1]) == "schedule" || std::string(argv[1]) == "back");
    if (schedule || (argc == 2 && (std::string(argv[1]) == "live" || std::string(argv[1]) == "reverse"))) {
        puts("shape,variant,steps,solve_s,total_s,heel_mm,mg,landed_mg,peak,mass_error_mg,momentum_error_Ns,"
             "exchange_Ns");
        for (int shape : {1, 2})
            for (int order = 0; order < (pipeline ? 6 : schedule ? 4 : 3); ++order) {
                int v = std::string(argv[1]) == "live" ? order : 2 - order;
                if (schedule)
                    v = std::string(argv[1]) == "schedule" ? order + 2 : 5 - order;
                if (pipeline) {
                    const int modes[] = {5, 6, 7, 10, 8, 9};
                    v = modes[std::string(argv[1]) == "pipeline" ? order : 5 - order];
                }
                SnowBed bed(shape, v, schedule);
                std::vector<Frame> frames;
                for (int f = 0; f <= 39; ++f) {
                    int n = f >= 19 && f <= 24 ? 8 : 1;
                    for (int j = 1; j <= n; ++j) {
                        frames.emplace_back();
                        frames.back().t = (f - 1 + double(j) / n) / 30.;
                    }
                }
                auto label = std::string(pipeline   ? "pipe"
                                         : schedule ? "sched"
                                                    : "live") +
                             std::to_string(shape) + std::to_string(v);
                if (v == 8 || v == 9) {
#ifdef MPM_RESIDENT
                    resident_powder(bed, frames, label);
#else
                    throw std::runtime_error("CUDA required");
#endif
                } else
                    simulate(frames, bed.foot, label, 1, &bed);
                if (schedule) {
                    std::ofstream out("build/" + label + ".height", std::ios::binary);
                    out.exceptions(std::ios::badbit | std::ios::failbit);
                    for (auto &frame : frames)
                        for (auto &col : frame.col)
                            out.write((char *)&col.x.y, sizeof(float));
                }
            }
        return 0;
    }
    if (argc != 1)
        return 2;
    puts("case,mode,events,clear_peak,mg,landed_mg,bound_mg,air_mg,exit_mg,max_y_mm,max_change_mm,heel_"
         "change_mm,seconds");
    for (std::string name : {"train", "held"}) {
        std::vector<Frame> frames(82);
        std::ifstream in("build/" + name + ".surface", std::ios::binary);
        static_assert(sizeof(Frame) == 64008);
        if (!in.read((char *)frames.data(), frames.size() * sizeof(Frame)))
            return 2;
        Collider foot;
        foot.h = .002f;
        foot.origin = {-.144f, -.012f, -.066f};
        foot.nx = 145;
        foot.ny = 37;
        foot.nz = 67;
        foot.band = .02f;
        foot.radius = .16f;
        foot.phi.resize(145 * 37 * 67);
        std::ifstream file(name == "held" ? "build/held.bin" : "build/other.bin", std::ios::binary);
        if (!file.read((char *)foot.phi.data(), foot.phi.size() * 4))
            return 2;
        foot.motion = {{.65, {.20f, .032f, .16f}, {0, 0, 0, 1}},
                       {.69, {.26f, .044f, .16f}, {0, 0, 0, 1}},
                       {1.1, {.26f, .165f, .16f}, {0, 0, 0, 1}}};
        for (int mode = 0; mode < 9; ++mode)
            simulate(frames, foot, name, mode);
    }
}
