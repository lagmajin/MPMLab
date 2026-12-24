// Simulates and renders snow, mud and sand one after another: the same block
// falls onto the same ball each time.
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <stdexcept>
#include <string>

#include "film_writer.h"
#include "mpmlab/dust.h"
#include "mpmlab/renderer.h"

using namespace mpm;

namespace {

struct Shot { const char* name; Material material; Look look; DustLook dust; };

std::vector<Shot> make_shots() {
    // Softer and stickier than the reference snow, so that a 0.4 m block breaks
    // into clumps instead of balancing on the ball.
    Material snow = make_snow(3e4f, 0.2f, 400);
    snow.compress = 0.03f;
    snow.stretch = 0.012f;
    snow.hardening = 8;
    return {
        {"snow", snow, {{0.86f, 0.89f, 0.93f}, 0.0f, 0.6f, 0.0025f, 0.03f, 0.30f, 0.006f, 1.15f, 0.25f},
         {6.0f, 0.7f, 0.22f, 0.05f, 1.1f, {0.97f, 0.975f, 0.98f}}},
        {"mud", make_mud(260, 14), {{0.105f, 0.058f, 0.032f}, 0.045f, 0.33f, 0.004f, 0.10f, 0.10f, 0.02f, 1.8f, 0.4f},
         {0, 0, 1, 0, 1, {1, 1, 1}}},  // wet, so no dust
        {"sand", make_sand(1e6f, 0.3f, 33), {{0.52f, 0.35f, 0.19f}, 0.0f, 0.6f, 0.0025f, 0.32f, 0.35f, 0.004f, 1.0f, 0.18f},
         {3.0f, 0.0f, 0.30f, 0.06f, 1.0f, {0.92f, 0.85f, 0.74f}}},
    };
}

// UV sphere around the origin.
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
    std::string backend = "cuda", out = "film.mp4", only, frames_dir;
    float dx = 0.008f, duration = 3, speed = 0.4f;
    int width = 1280, height = 720, samples = 48, fps = 30;
    bool denoise = true, haze = true;
    for (int i = 1; i < argc; ++i) {
        const std::string a = argv[i];
        if (a == "--help") {
            std::puts("mpmfilm [--backend cuda|cpu] [--dx m] [--seconds per-shot] [--speed 1 is real time] [--fps n]\n"
                      "        [--width n] [--height n] [--samples n] [--no-denoise] [--no-dust] [--only snow|mud|sand]\n"
                      "        [--out film.mp4 | --frames dir]   film.mp4 needs ffmpeg on PATH");
            return 0;
        }
        if (a == "--no-denoise") { denoise = false; continue; }
        if (a == "--no-dust") { haze = false; continue; }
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
        else if (a == "--frames") frames_dir = v;
        else throw std::invalid_argument("unknown option " + a);
    }
    if (backend != "cpu" && backend != "cuda") throw std::invalid_argument("unknown backend " + backend);
    if (fps <= 0 || !(speed > 0) || samples <= 0 || width <= 0 || height <= 0 || width % 2 || height % 2)
        throw std::invalid_argument("sizes must be positive and even");
    const bool cuda = backend == "cuda";

    FilmWriter writer(out, frames_dir, width, height, fps);

    // Timings go to the console and to a log next to the film.
    struct Log {
        std::FILE* f;
        ~Log() { if (f) std::fclose(f); }
    } log{std::fopen((out + ".log").c_str(), "w")};
    auto report = [&log](const std::string& line) {
        std::printf("%s\n", line.c_str());
        std::fflush(stdout);
        if (log.f) { std::fprintf(log.f, "%s\n", line.c_str()); std::fflush(log.f); }
    };
    char line[200];

    const float radius = 0.14f;
    const Vec3 center = {1, radius, 1};
    auto renderer = cuda ? make_cuda_renderer() : make_cpu_renderer();
    bool any = false;
    for (const Shot& shot : make_shots()) {
        if (!only.empty() && only != shot.name) continue;
        any = true;
        Params p = make_params({2, 1, 2}, dx, shot.material);
        p.wall_friction = 0.7f;
        Particles q;
        fill_box(q, p, {0.82f, 0.36f, 0.80f}, {0.36f, 0.44f, 0.36f}, 731);
        for (Vec3& v : q.v) v = {0, -1.2f, 0};
        const std::vector<Vec3> rest = q.x;
        Collider ball = make_collider(sphere_mesh(radius), dx);
        ball.motion = {{0, center, {0, 0, 0, 1}}};
        ball.friction = 0.5f;
        auto solver = cuda ? make_cuda_solver(p) : make_cpu_solver(p, true);
        solver->set_colliders({ball});
        solver->upload(q);
        std::snprintf(line, sizeof line, "%s: %zu particles, dx %g m, %s", shot.name, q.size(), dx, backend.c_str());
        report(line);
        Dust dust(shot.dust, 97);
        const int frames = (int)std::lround(duration * fps);
        for (int f = 0; f < frames; ++f) {
            const auto t0 = std::chrono::steady_clock::now();
            int steps = 0;
            if (f) {
                steps = solver->advance((f - 1) * speed / (double)fps, speed / (double)fps);
                solver->download(q);
            }
            if (haze) dust.update(p, q, f * speed / (double)fps, f ? speed / fps : 0.0f, center, radius);
            const double sim = seconds_since(t0);
            const auto t1 = std::chrono::steady_clock::now();
            const float turn = 0.55f + 0.16f * f / frames;  // slow orbit
            View view{};
            view.look = shot.look;
            view.camera = {{1 + 2.35f * sinf(turn), 0.95f, 1 + 2.35f * cosf(turn)}, {1, 0.24f, 1}, 27, 0.006f};
            view.width = width;
            view.height = height;
            view.samples = samples;
            view.frame = f;
            view.denoise = denoise;
            view.ball = center;
            view.ball_radius = radius;
            view.haze = dust.points();
            view.haze_albedo = shot.dust.albedo;
            const std::vector<unsigned char> rgb = tonemap(renderer->render(p, q.x, rest, view));
            writer.add(rgb, shot.name, f);
            std::snprintf(line, sizeof line, "  %s %d/%d: %d steps, simulate %.2f s, render %.2f s", shot.name,
                          f + 1, frames, steps, sim, seconds_since(t1));
            report(line);
        }
    }
    if (!any) throw std::invalid_argument("unknown shot " + only);
    report("done: " + writer.finish());
    return 0;
} catch (const std::exception& e) {
    std::fprintf(stderr, "error: %s\n", e.what());
    return 1;
}
