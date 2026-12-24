// A wave runs into a sand castle. The sand is MPM, the water FLIP.
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <random>
#include <stdexcept>
#include <string>

#include "film_writer.h"
#include "mpmlab/renderer.h"
#include "mpmlab/water.h"

using namespace mpm;

namespace {

const Vec3 KEEP = {1.35f, 0, 1.10f};  // center of the castle

// A keep, four round towers and walls between them, with battlements.
bool in_castle(Vec3 x) {
    const float a = x.x - KEEP.x, c = x.z - KEEP.z, y = x.y;
    auto battlement = [&](float along, float top) { return y < top || (y < top + 0.035f && std::fmod(along + 10, 0.07f) < 0.038f); };
    if (std::fabs(a) < 0.11f && std::fabs(c) < 0.11f) {
        const bool rim = std::fabs(a) > 0.07f || std::fabs(c) > 0.07f;
        return rim ? battlement(std::fabs(a) > std::fabs(c) ? c : a, 0.36f) : y < 0.34f;
    }
    const float ta = std::fabs(a) - 0.24f, tc = std::fabs(c) - 0.24f, r = std::hypot(ta, tc);
    const float width = 0.078f - 0.05f * y;  // towers taper
    if (r < width) return y < 0.27f;
    if (r < 0.085f && y > 0.225f) return y < 0.27f;  // and flare at the top
    const bool wall = (std::fabs(ta) < 0.032f && std::fabs(c) < 0.24f) || (std::fabs(tc) < 0.032f && std::fabs(a) < 0.24f);
    if (wall) {
        const bool gate = a < 0 && std::fabs(c) < 0.045f && std::hypot(c, std::max(0.0f, y - 0.07f)) < 0.045f;
        return !gate && battlement(std::fabs(ta) < 0.032f ? c : a, 0.16f);
    }
    return y < 0.02f && std::fabs(a) < 0.36f && std::fabs(c) < 0.36f;
}

double seconds_since(std::chrono::steady_clock::time_point t) {
    return std::chrono::duration<double>(std::chrono::steady_clock::now() - t).count();
}

}  // namespace

int main(int argc, char** argv) try {
    std::string backend = "cuda", out = "castle.mp4", folder;
    float dx = 0.012f, water_dx = 0.02f, duration = 6, speed = 0.4f;
    int width = 1280, height = 720, samples = 64, fps = 30;
    bool dry = false;
    int still = -1;
    float foam = 2.2f, foam_rate = 600;
    for (int i = 1; i < argc; ++i) {
        const std::string a = argv[i];
        if (a == "--help") {
            std::puts("mpmcastle [--backend cuda|cpu] [--dx m] [--water-dx m] [--seconds n]\n"
                      "          [--speed 1 is real time] [--fps n] [--width n] [--height n]\n"
                      "          [--samples n] [--no-water] [--out castle.mp4 | --frames dir]\n"
                      "The water always runs on the CPU.");
            return 0;
        }
        if (a == "--no-water") { dry = true; continue; }
        if (i + 1 >= argc) throw std::invalid_argument("missing value for " + a);
        const std::string v = argv[++i];
        if (a == "--backend") backend = v;
        else if (a == "--dx") dx = std::stof(v);
        else if (a == "--water-dx") water_dx = std::stof(v);
        else if (a == "--seconds") duration = std::stof(v);
        else if (a == "--speed") speed = std::stof(v);
        else if (a == "--fps") fps = std::stoi(v);
        else if (a == "--width") width = std::stoi(v);
        else if (a == "--height") height = std::stoi(v);
        else if (a == "--samples") samples = std::stoi(v);
        else if (a == "--out") out = v;
        else if (a == "--frames") folder = v;
        else if (a == "--still") still = std::stoi(v);       // draw only this frame
        else if (a == "--foam") foam = std::stof(v);         // whitewater opacity
        else if (a == "--foam-rate") foam_rate = std::stof(v);
        else throw std::invalid_argument("unknown option " + a);
    }
    if (backend != "cpu" && backend != "cuda") throw std::invalid_argument("unknown backend " + backend);
    if (fps <= 0 || !(speed > 0) || samples <= 0 || width <= 0 || height <= 0 || width % 2 || height % 2)
        throw std::invalid_argument("sizes must be positive and even");
    const bool cuda = backend == "cuda";

    Material sand = make_sand(4e5f, 0.3f, 36);
    sand.cohesion = 2000;
    Params p = make_params({2.4f, 0.8f, 2.2f}, dx, sand);
    p.wall_friction = 0.7f;
    Particles q;
    std::mt19937 rng(11);
    auto jitter = [&] { return (float)(rng() >> 8) / 16777216.0f; };
    const float d = dx / 2;
    for (int k = 0; k * d < p.size.z; ++k)
        for (int j = 0; j * d < 0.42f; ++j)
            for (int i = 0; i * d < p.size.x; ++i) {
                const float a = jitter(), b = jitter(), c = jitter();
                const Vec3 x = {(i + a) * d, (j + b) * d, (k + c) * d};
                if (in_castle(x)) q.add(x, {0, 0, 0});
            }
    const std::vector<Vec3> rest = q.x;
    std::vector<float> damp(q.size(), 0.25f), immersed;
    std::vector<Vec3> push(q.size(), Vec3{0, 0, 0});

    Water water(p.size, water_dx, true);
    water.foam_rate = foam_rate;
    if (!dry) water.fill_box({0, 0, 0}, {0.50f, 0.38f, p.size.z}, {1.5f, 0, 0}, 5);

    auto solver = cuda ? make_cuda_solver(p) : make_cpu_solver(p, true);
    auto renderer = cuda ? make_cuda_renderer() : make_cpu_renderer();
    solver->upload(q);
    FilmWriter writer(out, folder, width, height, fps);
    std::printf("%zu sand and %zu water particles, %s\n", q.size(), water.particles().size(), backend.c_str());

    double time = 0;
    const int frames = (int)std::lround(duration * fps);
    for (int f = 0; f < frames; ++f) {
        const auto t0 = std::chrono::steady_clock::now();
        const double end = f * (double)speed / fps;
        int steps = 0;
        while (end - time > 1e-7) {
            // Water moves at most half a cell per step.
            const double limit = std::min(1.0 / 200, 0.5 * water_dx / std::max(water.max_speed(), 1.0f));
            const float dt = (float)((end - time) / std::ceil((end - time) / limit));
            water.step(dt, p, q, push, immersed);
            for (size_t i = 0; i < q.size(); ++i) {
                // Pores fill in about 0.15 s and drain back slowly to damp.
                damp[i] += immersed[i] > 0.3f ? (1 - damp[i]) * std::min(1.0f, dt * immersed[i] / 0.15f)
                                              : (0.55f - damp[i]) * (damp[i] > 0.55f ? dt / 1.5f : 0.0f);
            }
            solver->set_coupling(push, damp);
            steps += solver->advance(time, dt);
            solver->download(q);
            time += dt;
        }
        const double sim = seconds_since(t0);
        if (still >= 0 && f != still) continue;
        const auto t1 = std::chrono::steady_clock::now();
        View view{};
        view.look = {{0.56f, 0.40f, 0.235f}, 0.0f, 0.6f, 0.0022f, 0.28f, 0.30f, 0.004f, 1.0f, 0.18f};
        const float turn = -0.62f + 0.10f * f / frames;
        view.camera = {{1.25f + 2.5f * std::sin(turn), 1.05f, 1.1f + 2.5f * std::cos(turn)}, {1.27f, 0.13f, 1.10f}, 25, 0.004f};
        view.width = width;
        view.height = height;
        view.samples = samples;
        view.frame = f;
        view.denoise = true;
        view.floor = {0.36f, 0.28f, 0.19f};  // damp beach
        view.damp = damp;
        view.water_spacing = water_dx;
        view.haze_albedo = {0.97f, 0.98f, 0.98f};
        for (const WaterParticle& w : water.particles()) {
            view.water.push_back(w.x);
        }
        // Whitewater: small dense specks, finer than the water itself.
        for (const FoamParticle& w : water.foam()) {
            const float r = (w.kind == SPRAY ? 0.14f : 0.20f) * water_dx;
            view.haze.push_back({w.x, r, foam * r * r * std::min(1.0f, 3 * w.life)});
        }
        writer.add(tonemap(renderer->render(p, q.x, rest, view)), "castle", f);
        std::printf("frame %d/%d: %d sand steps, %zu water, simulate %.1f s, render %.1f s\n", f + 1, frames, steps,
                    water.particles().size(), sim, seconds_since(t1));
        std::fflush(stdout);
    }
    std::printf("done: %s\n", writer.finish().c_str());
    return 0;
} catch (const std::exception& e) {
    std::fprintf(stderr, "error: %s\n", e.what());
    return 1;
}
