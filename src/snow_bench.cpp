#include "foot_scene.h"
#include <algorithm>
#include <chrono>
#include <cstdio>
using namespace mpm;

// Compare identical initial states and exchange scales in alternating order.
int main() {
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
