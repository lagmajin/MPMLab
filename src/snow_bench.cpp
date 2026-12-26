#include "foot_scene.h"
#include <algorithm>
#include <chrono>
#include <cstdio>
using namespace mpm;

// Compare identical initial states and exchange scales in alternating order.
int main(int argc, char **argv) {
    Params p;
    Particles initial, base;
    Collider c;
    foot_scene(make_snow(35000, .2f, 150), 2, 2, 2, p, c, initial);
    auto solver = make_cuda_solver(p);
    solver->set_colliders({c});
    solver->upload(initial);
    solver->advance(0, .65);
    solver->download(base);
    std::vector<float> scales(base.size(), 1);
    bool pipeline = argc == 2 && std::string(argv[1]) == "pipeline";
    if (pipeline || (argc == 2 && std::string(argv[1]) == "schedule")) {
        puts("trial,variant,steps,ms,rms_mm,max_mm,batches");
        Particles ref;
        for (int trial = -1; trial < 8; ++trial) {
            for (int j = 0; j < 4; ++j) {
                int mode = trial < 0 ? j : (trial + (trial < 4 ? j : 3 - j)) % 4;
                auto run = make_cuda_solver(p);
                run->snow_fast_path(true);
                run->snow_schedule(pipeline || (mode & 1), pipeline || (mode & 2));
                if (pipeline)
                    run->snow_pipeline(mode & 1, mode & 2);
                run->set_colliders({c});
                run->upload(base);
                run->exchange(scales, base.v);
                run->max_signal();
                Particles out;
                auto t = std::chrono::steady_clock::now();
                int steps = run->advance(.65, .04);
                run->download(out);
                double ms =
                    std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t).count();
                if (trial < 0 && j == 0)
                    ref = out;
                double square = 0, peak = 0;
                for (size_t i = 0; i < out.size(); ++i) {
                    double diff = 1000 * length(out.x[i] - ref.x[i]);
                    square += diff * diff;
                    peak = std::max(peak, diff);
                }
                if (!std::isfinite(square))
                    return 2;
                if (trial >= 0)
                    printf("%d,%d,%d,%.4f,%.8f,%.8f,%lld\n", trial, mode + (pipeline ? 5 : 2), steps, ms,
                           sqrt(square / out.size()), peak, run->schedule_stats().batches);
                fflush(stdout);
            }
        }
        return 0;
    }
    puts("pair,fast,steps,ms,rms_mm,max_mm");
    for (int pair = 0; pair < 6; ++pair) {
        Particles first;
        for (int pass = 0; pass < 2; ++pass) {
            bool fast = (pass + pair) % 2;
            solver->snow_fast_path(fast);
            solver->upload(base);
            solver->exchange(scales, base.v);
            solver->max_signal();
            Particles end;
            auto start = std::chrono::steady_clock::now();
            int steps = solver->advance(.65, .04);
            solver->download(end);
            double ms =
                std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - start).count();
            if (!pass)
                first = end;
            double rms = 0, peak = 0;
            for (size_t i = 0; i < end.size(); ++i) {
                double diff = 1000 * length(first.x[i] - end.x[i]);
                rms += diff * diff;
                peak = std::max(peak, diff);
            }
            if (!std::isfinite(rms))
                return 2;
            printf("%d,%d,%d,%.4f,%.8f,%.8f\n", pair, fast, steps, ms, sqrt(rms / end.size()), peak);
            fflush(stdout);
        }
    }
}
