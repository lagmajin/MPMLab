#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <random>
#include <string>

#include "mpmlab/solver.h"

using namespace mpm;

static int failures = 0;
static void check(bool ok, const char* name, double value) {
    std::printf("%s  %-46s %g\n", ok ? "ok  " : "FAIL", name, value);
    if (!ok) ++failures;
}

static bool use_cuda = false;
static std::unique_ptr<Solver> make(const Params& p) {
    return use_cuda ? make_cuda_solver(p) : make_cpu_solver(p);
}

static void test_svd() {
    std::mt19937 rng(1);
    std::uniform_real_distribution<float> d(-0.4f, 0.4f);
    double worst = 0;
    for (int t = 0; t < 10000; ++t) {
        Mat3 F = identity3(), U, V;
        for (auto& r : F.m) for (float& a : r) a += d(rng);
        float s[3];
        svd3(F, U, s, V);
        const Mat3 R = mul_diag_t(U, s, V);
        const float one[3] = {1, 1, 1};
        const Mat3 I = mul_diag_t(V, one, V);
        for (int i = 0; i < 3; ++i)
            for (int j = 0; j < 3; ++j) {
                worst = std::max(worst, (double)std::fabs(R.m[i][j] - F.m[i][j]));
                worst = std::max(worst, (double)std::fabs(I.m[i][j] - (i == j)));
            }
    }
    check(worst < 5e-6, "SVD reconstruction error", worst);
}

static void test_projection() {
    const SandParams p = make_sand(1e6f, 0.3f, 35);
    std::mt19937 rng(2);
    std::uniform_real_distribution<float> d(-0.02f, 0.015f);
    double volume_error = 0, yield = -1;
    for (int t = 0; t < 10000; ++t) {
        float e[3] = {d(rng), d(rng), d(rng)}, vc = std::max(0.0f, d(rng));
        const double before = (double)e[0] + e[1] + e[2] + vc;
        project_sand(p, e, vc);
        const double tr = (double)e[0] + e[1] + e[2];
        volume_error = std::max(volume_error, std::fabs(tr + vc - before));
        double n = 0;
        for (float a : e) n += (a - tr / 3) * (a - tr / 3);
        yield = std::max(yield, 2 * p.mu * std::sqrt(n) + p.alpha * (3 * p.lambda + 2 * p.mu) * tr);
    }
    check(volume_error < 1e-7, "projection keeps total volume", volume_error);
    check(yield < 0.1, "stress on or inside the yield surface (Pa)", yield);
}

// Linear momentum, and angular momentum including the APIC affine part.
static void momentum(const Params& p, const Particles& q, double P[3], double L[3]) {
    for (int a = 0; a < 3; ++a) P[a] = L[a] = 0;
    const double D = p.dx * p.dx / 4.0;
    for (size_t i = 0; i < q.size(); ++i) {
        const double x[3] = {q.x[i].x, q.x[i].y, q.x[i].z}, v[3] = {q.v[i].x, q.v[i].y, q.v[i].z};
        for (int a = 0; a < 3; ++a) {
            const int b = (a + 1) % 3, c = (a + 2) % 3;
            P[a] += p.mass * v[a];
            L[a] += p.mass * (x[b] * v[c] - x[c] * v[b] + D * (q.C[i].m[c][b] - q.C[i].m[b][c]));
        }
    }
}

static void test_conservation() {
    Params p = make_params({1, 1, 1}, 0.05f, 1600, make_sand(1e6f, 0.3f, 35));
    p.walls = 0;
    p.gravity = {0, 0, 0};
    Particles q;
    fill_box(q, p, {0.35f, 0.35f, 0.35f}, {0.3f, 0.3f, 0.3f}, 3);
    for (size_t i = 0; i < q.size(); ++i) {  // spin plus squeeze, so stress is active
        const Vec3 r = q.x[i] - Vec3{0.5f, 0.5f, 0.5f};
        q.v[i] = {-3 * r.y - r.x + 0.2f, 3 * r.x - r.y, -r.z};
    }
    double P0[3], L0[3], P1[3], L1[3];
    momentum(p, q, P0, L0);
    auto s = make(p);
    s->upload(q);
    s->advance(0.05f);
    s->download(q);
    momentum(p, q, P1, L1);
    double dp = 0, dl = 0, sp = 0, sl = 0;
    for (int a = 0; a < 3; ++a) {
        dp += std::fabs(P1[a] - P0[a]); sp += std::fabs(P0[a]);
        dl += std::fabs(L1[a] - L0[a]); sl += std::fabs(L0[a]);
    }
    check(dp / sp < 1e-4, "linear momentum drift", dp / sp);
    check(dl / sl < 1e-4, "angular momentum drift", dl / sl);

    p.gravity = {0, -9.81f, 0};
    Particles f;
    fill_box(f, p, {0.35f, 0.5f, 0.35f}, {0.3f, 0.3f, 0.3f}, 3);
    auto g = make(p);
    g->upload(f);
    g->advance(0.1f);
    g->download(f);
    momentum(p, f, P1, L1);
    const double v = P1[1] / (p.mass * f.size());
    check(std::fabs(v + 0.981) < 1e-3, "free-fall speed after 0.1 s", v);
}

struct Pile { double runout, height; };
static Pile collapse(float dx, float friction, Particles* final = nullptr) {
    const Params p = make_params({1.6f, 0.6f, 1.6f}, dx, 1600, make_sand(1e6f, 0.3f, friction));
    Particles q;
    fill_box(q, p, {0.6f, 0, 0.6f}, {0.4f, 0.4f, 0.4f}, 731);
    auto s = make(p);
    s->upload(q);
    s->advance(1.0f);
    s->download(q);
    std::vector<double> r, h;
    for (Vec3 x : q.x) {
        r.push_back(std::hypot(x.x - 0.8, x.z - 0.8));
        h.push_back(x.y);
    }
    std::sort(r.begin(), r.end());
    std::sort(h.begin(), h.end());
    if (final) *final = q;
    return {r[r.size() * 98 / 100], h[h.size() * 98 / 100]};
}

static void test_collapse() {
    const Pile low = collapse(0.04f, 20), base = collapse(0.04f, 35), fine = collapse(0.027f, 35);
    std::printf("      runout/height: 20 deg %.3f/%.3f, 35 deg %.3f/%.3f, finer %.3f/%.3f m\n",
                low.runout, low.height, base.runout, base.height, fine.runout, fine.height);
    check(low.runout > base.runout, "less friction spreads farther", low.runout / base.runout);
    check(low.height < base.height, "less friction piles lower", low.height / base.height);
    const double change = std::fabs(fine.runout / base.runout - 1);
    check(change < 0.12, "runout change with resolution", change);
}

static void test_checkpoint() {
    State s;
    s.params = make_params({0.8f, 0.6f, 0.8f}, 0.05f, 1600, make_sand(1e6f, 0.3f, 35));
    fill_box(s.particles, s.params, {0.3f, 0, 0.3f}, {0.2f, 0.4f, 0.2f}, 7);
    auto a = make_cpu_solver(s.params);
    a->upload(s.particles);
    a->advance(0.05f);
    a->download(s.particles);
    s.frame = 3;
    save_checkpoint("test_state.mpm", s);
    a->advance(0.05f);
    Particles expected, got;
    a->download(expected);
    const State r = load_checkpoint("test_state.mpm");
    auto b = make_cpu_solver(r.params);
    b->upload(r.particles);
    b->advance(0.05f);
    b->download(got);
    std::remove("test_state.mpm");
    const bool same = r.frame == 3 && got.size() == expected.size() &&
        !std::memcmp(got.x.data(), expected.x.data(), got.size() * sizeof(Vec3)) &&
        !std::memcmp(got.F.data(), expected.F.data(), got.size() * sizeof(Mat3));
    check(same, "CPU resume is bit-exact", same);
}

static void test_cuda_matches_cpu() {
    const Params p = make_params({0.8f, 0.6f, 0.8f}, 0.05f, 1600, make_sand(1e6f, 0.3f, 35));
    Particles q, a, b;
    fill_box(q, p, {0.3f, 0, 0.3f}, {0.2f, 0.4f, 0.2f}, 7);
    auto c = make_cpu_solver(p);
    auto g = make_cuda_solver(p);
    c->upload(q); g->upload(q);
    c->advance(0.05f); g->advance(0.05f);
    c->download(a); g->download(b);
    double worst = 0;
    for (size_t i = 0; i < a.size(); ++i) worst = std::max(worst, (double)length(a.x[i] - b.x[i]));
    check(worst < 0.01 * p.dx, "CUDA vs CPU position difference (m)", worst);
}

int main(int argc, char** argv) {
    use_cuda = argc > 1 && std::string(argv[1]) == "cuda";
    try {
        if (!use_cuda) { test_svd(); test_projection(); test_checkpoint(); }
        test_conservation();
        test_collapse();
        if (use_cuda) test_cuda_matches_cpu();
    } catch (const std::exception& e) {
        std::printf("FAIL  %s\n", e.what());
        return 1;
    }
    return failures ? 1 : 0;
}
