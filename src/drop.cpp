// A heavy and a light ball thrown along beds of snow and sand. The material
// pushes them back (docs/theory/04-rigid-coupling.md).
#include <chrono>
#include <cmath>
#include <cstdio>
#include <stdexcept>
#include <string>

#include "film_writer.h"
#include "mpmlab/renderer.h"

using namespace mpm;

namespace {

struct Shot { const char* name; Material material; Look look; float depth; };

std::vector<Shot> make_shots() {
    Material snow = make_snow(3e4f, 0.2f, 300);
    snow.compress = 0.03f;
    snow.stretch = 0.012f;
    snow.hardening = 8;
    return {
        {"snow", snow, {{0.86f, 0.89f, 0.93f}, 0.0f, 0.6f, 0.0025f, 0.03f, 0.30f, 0.006f, 1.15f, 0.25f}, 0.12f},
        {"sand", make_sand(4e5f, 0.3f, 33),
         {{0.52f, 0.35f, 0.19f}, 0.0f, 0.6f, 0.0025f, 0.32f, 0.35f, 0.004f, 1.0f, 0.18f}, 0.10f},
    };
}

Mesh sphere_mesh(float r) {
    const int n = 32;
    Mesh m;
    for (int j = 0; j <= n; ++j)
        for (int i = 0; i < 2 * n; ++i) {
            const float a = PI * j / n, b = PI * i / n;
            m.vertices.push_back({r * sinf(a) * cosf(b), r * cosf(a), r * sinf(a) * sinf(b)});
        }
    for (int j = 0; j < n; ++j)
        for (int i = 0; i < 2 * n; ++i) {
            const int a = j * 2 * n + i, b = j * 2 * n + (i + 1) % (2 * n);
            m.indices.insert(m.indices.end(), {a, b, a + 2 * n, b, b + 2 * n, a + 2 * n});
        }
    return m;
}

double seconds_since(std::chrono::steady_clock::time_point t) {
    return std::chrono::duration<double>(std::chrono::steady_clock::now() - t).count();
}

}  // namespace

int main(int argc, char** argv) try {
    std::string backend = "cuda", out = "drop.mp4", only, folder;
    float dx = 0.008f, duration = 4, speed = 0.4f;
    int width = 1280, height = 720, samples = 48, fps = 30;
    for (int i = 1; i < argc; ++i) {
        const std::string a = argv[i];
        if (a == "--help") {
            std::puts("mpmdrop [--backend cuda|cpu] [--dx m] [--seconds per-shot] [--speed 1 is real time] [--fps n]\n"
                      "        [--width n] [--height n] [--samples n] [--only snow|sand] [--out drop.mp4 | --frames dir]");
            return 0;
        }
        if (i + 1 >= argc) throw std::invalid_argument("missing value for " + a);
        const std::string v = argv[++i];
        if (a == "--backend") backend = v;
        else if (a == "--dx") dx = std::stof(v);
        else if (a == "--seconds") duration = std::stof(v);
        else if (a == "--speed") speed = std::stof(v);
        else if (a == "--fps") fps = std::stoi(v);
        else if (a == "--width") width = std::stoi(v);
        else if (a == "--height") height = std::stoi(v);
        else if (a == "--samples") samples = std::stoi(v);
        else if (a == "--only") only = v;
        else if (a == "--out") out = v;
        else if (a == "--frames") folder = v;
        else throw std::invalid_argument("unknown option " + a);
    }
    if (backend != "cpu" && backend != "cuda") throw std::invalid_argument("unknown backend " + backend);
    if (fps <= 0 || !(speed > 0) || samples <= 0 || width <= 0 || height <= 0 || width % 2 || height % 2)
        throw std::invalid_argument("sizes must be positive and even");
    const bool cuda = backend == "cuda";

    FilmWriter writer(out, folder, width, height, fps);
    auto renderer = cuda ? make_cuda_renderer() : make_cpu_renderer();
    const float radius = 0.09f;
    const float density[2] = {2600, 250};  // stone and light wood
    const Vec3 tint[2] = {{0.16f, 0.17f, 0.19f}, {0.75f, 0.12f, 0.08f}};
    bool any = false;
    for (const Shot& shot : make_shots()) {
        if (!only.empty() && only != shot.name) continue;
        any = true;
        Params p = make_params({1.4f, 0.7f, 0.6f}, dx, shot.material);
        p.wall_friction = 0.7f;
        Particles q;
        fill_box(q, p, {0, 0, 0}, {p.size.x, shot.depth, p.size.z}, 731);
        const std::vector<Vec3> rest = q.x;
        auto solver = cuda ? make_cuda_solver(p) : make_cpu_solver(p, true);
        std::vector<RigidBody> balls;
        for (int i = 0; i < 2; ++i) {
            RigidBody b = make_body(sphere_mesh(radius), dx, density[i]);
            b.x = {0.16f, shot.depth + 0.20f, i == 0 ? 0.19f : 0.41f};
            b.v = {i == 0 ? 1.8f : 2.0f, -0.6f, 0};
            balls.push_back(b);
        }
        solver->set_bodies(balls);
        solver->upload(q);
        std::printf("%s: %zu particles, dx %g m, %s\n", shot.name, q.size(), dx, backend.c_str());
        const int frames = (int)std::lround(duration * fps);
        for (int f = 0; f < frames; ++f) {
            const auto t0 = std::chrono::steady_clock::now();
            int steps = 0;
            if (f) {
                steps = solver->advance((f - 1) * speed / (double)fps, speed / (double)fps);
                solver->download(q);
            }
            const double sim = seconds_since(t0);
            const auto t1 = std::chrono::steady_clock::now();
            View view{};
            view.look = shot.look;
            view.camera = {{0.76f, 0.90f, 1.82f}, {0.70f, 0.09f, 0.30f}, 30, 0.004f};
            view.width = width;
            view.height = height;
            view.samples = samples;
            view.frame = f;
            view.denoise = true;
            for (size_t i = 0; i < solver->bodies().size(); ++i) {
                const RigidBody& b = solver->bodies()[i];
                view.spheres.push_back({b.x, radius, b.rotation(), tint[i]});
            }
            writer.add(tonemap(renderer->render(p, q.x, rest, view)), shot.name, f);
            std::printf("  %s %d/%d: %d steps, simulate %.2f s, render %.2f s", shot.name, f + 1, frames, steps, sim,
                        seconds_since(t1));
            for (const RigidBody& b : solver->bodies()) std::printf(", ball (%.2f %.3f)", b.x.x, b.x.y);
            std::printf("\n");
            std::fflush(stdout);
        }
    }
    if (!any) throw std::invalid_argument("unknown shot " + only);
    std::printf("done: %s\n", writer.finish().c_str());
    return 0;
} catch (const std::exception& e) {
    std::fprintf(stderr, "error: %s\n", e.what());
    return 1;
}
