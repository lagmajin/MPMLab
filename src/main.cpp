#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <stdexcept>
#include <string>

#include "mpmlab/solver.h"

using namespace mpm;

int main(int argc, char** argv) try {
    std::string backend = "cpu", out = "out", resume;
    float dx = 0.02f, friction = 35;
    int frames = 48, fps = 24, checkpoint_every = 24;
    for (int i = 1; i < argc; ++i) {
        const std::string a = argv[i];
        if (a == "--help") {
            std::puts("mpmlab [--backend cpu|cuda] [--dx m] [--friction deg] [--frames last]\n"
                      "       [--fps n] [--checkpoint-every n] [--out dir] [--resume file]");
            return 0;
        }
        if (i + 1 >= argc) throw std::invalid_argument("missing value for " + a);
        const std::string v = argv[++i];
        if (a == "--backend") backend = v;
        else if (a == "--dx") dx = std::stof(v);
        else if (a == "--friction") friction = std::stof(v);
        else if (a == "--frames") frames = std::stoi(v);
        else if (a == "--fps") fps = std::stoi(v);
        else if (a == "--checkpoint-every") checkpoint_every = std::stoi(v);
        else if (a == "--out") out = v;
        else if (a == "--resume") resume = v;
        else throw std::invalid_argument("unknown option " + a);
    }
    if (backend != "cpu" && backend != "cuda") throw std::invalid_argument("unknown backend " + backend);
    if (fps <= 0) throw std::invalid_argument("fps must be positive");

    State s;
    if (resume.empty()) {
        // A 0.4 x 0.8 x 0.4 m sand column in a 2 x 1 x 2 m box.
        s.params = make_params({2, 1, 2}, dx, 1600, make_sand(1e6f, 0.3f, friction));
        fill_box(s.particles, s.params, {0.8f, 0, 0.8f}, {0.4f, 0.8f, 0.4f}, 731);
    } else {
        s = load_checkpoint(resume);
    }
    auto solver = backend == "cuda" ? make_cuda_solver(s.params) : make_cpu_solver(s.params);
    solver->upload(s.particles);
    std::filesystem::create_directories(out);
    std::printf("%zu particles, %d x %d x %d nodes, %s\n", s.particles.size(), s.params.nx,
                s.params.ny, s.params.nz, backend.c_str());
    char name[64];
    while (s.frame < frames) {
        const auto start = std::chrono::steady_clock::now();
        const int steps = solver->advance(1.0f / fps);
        solver->download(s.particles);
        const double sec = std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count();
        ++s.frame;
        s.time += 1.0 / fps;
        std::snprintf(name, sizeof name, "/sand.%04d.ply", s.frame);
        save_ply(out + name, s.particles);
        if (checkpoint_every > 0 && s.frame % checkpoint_every == 0) {
            std::snprintf(name, sizeof name, "/state.%04d.mpm", s.frame);
            save_checkpoint(out + name, s);
        }
        std::printf("frame %d: %d steps, %.2f s\n", s.frame, steps, sec);
        std::fflush(stdout);
    }
    return 0;
} catch (const std::exception& e) {
    std::fprintf(stderr, "error: %s\n", e.what());
    return 1;
}
