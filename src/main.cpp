#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <stdexcept>
#include <string>

#include "mpmlab/solver.h"

using namespace mpm;

int main(int argc, char** argv) try {
    std::string backend = "cpu", out = "out", resume, collider, motion;
    float dx = 0.02f, friction = 35, collider_friction = 0.6f;
    std::string material = "sand";
    bool vdb = false;
    int frames = 48, fps = 24, checkpoint_every = 24;
    for (int i = 1; i < argc; ++i) {
        const std::string a = argv[i];
        if (a == "--help") {
            std::puts("mpmlab [--backend cpu|cuda] [--material sand|snow|mud|water|all] [--dx m] [--friction deg]\n"
                      "       [--frames last] [--fps n] [--checkpoint-every n] [--vdb] [--out dir] [--resume file]\n"
                      "       [--collider mesh.obj [--motion keys.txt] [--collider-friction mu]]");
            return 0;
        }
        if (a == "--vdb") { vdb = true; continue; }
        if (i + 1 >= argc) throw std::invalid_argument("missing value for " + a);
        const std::string v = argv[++i];
        if (a == "--backend") backend = v;
        else if (a == "--material") material = v;
        else if (a == "--dx") dx = std::stof(v);
        else if (a == "--friction") friction = std::stof(v);
        else if (a == "--frames") frames = std::stoi(v);
        else if (a == "--fps") fps = std::stoi(v);
        else if (a == "--checkpoint-every") checkpoint_every = std::stoi(v);
        else if (a == "--out") out = v;
        else if (a == "--resume") resume = v;
        else if (a == "--collider") collider = v;
        else if (a == "--motion") motion = v;
        else if (a == "--collider-friction") collider_friction = std::stof(v);
        else throw std::invalid_argument("unknown option " + a);
    }
    if (backend != "cpu" && backend != "cuda") throw std::invalid_argument("unknown backend " + backend);
    if (!motion.empty() && collider.empty()) throw std::invalid_argument("--motion needs --collider");
    if (fps <= 0) throw std::invalid_argument("fps must be positive");

    State s;
    if (resume.empty()) {
        // One 0.4 x 0.8 x 0.4 m column, or four of them that run into each
        // other, in a 2 x 1 x 2 m box. Material indices follow `Model`.
        const std::vector<Material> all = {make_sand(1e6f, 0.3f, friction), make_snow(), make_mud(),
                                           make_water()};
        const char* names[] = {"sand", "snow", "mud", "water"};
        if (material == "all") {
            s.params = make_params({2, 1, 2}, dx, all);
            for (int m = 0; m < 4; ++m)
                fill_box(s.particles, s.params, {m & 1 ? 1.1f : 0.5f, 0, m & 2 ? 1.1f : 0.5f},
                         {0.4f, 0.8f, 0.4f}, 731 + m, m);
        } else {
            int m = 0;
            while (m < 4 && material != names[m]) ++m;
            if (m == 4) throw std::invalid_argument("unknown material " + material);
            s.params = make_params({2, 1, 2}, dx, all[m]);
            if (material == "water") s.params.wall_friction = 0;
            fill_box(s.particles, s.params, {0.8f, 0, 0.8f}, {0.4f, 0.8f, 0.4f}, 731);
        }
    } else {
        s = load_checkpoint(resume);
    }
    auto solver = backend == "cuda" ? make_cuda_solver(s.params) : make_cpu_solver(s.params);
    solver->upload(s.particles);
    if (!collider.empty()) {
        Collider c = make_collider(load_obj(collider), s.params.dx);
        c.friction = collider_friction;
        if (!motion.empty()) c.motion = load_motion(motion);
        solver->set_colliders({c});
    }
    std::filesystem::create_directories(out);
    std::printf("%zu particles, %d x %d x %d nodes, %s\n", s.particles.size(), s.params.nx,
                s.params.ny, s.params.nz, backend.c_str());
    char name[64];
    while (s.frame < frames) {
        const auto start = std::chrono::steady_clock::now();
        const int steps = solver->advance(s.time, 1.0 / fps);
        solver->download(s.particles);
        const double sec = std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count();
        ++s.frame;
        s.time += 1.0 / fps;
        std::snprintf(name, sizeof name, "/frame.%04d.ply", s.frame);
        save_ply(out + name, s.particles);
        if (vdb) {
            std::snprintf(name, sizeof name, "/frame.%04d.vdb", s.frame);
            save_vdb(out + name, s.params, s.particles);
        }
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
