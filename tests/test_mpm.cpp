#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <random>
#include <string>

#include "mpmlab/solver.h"
#include "mpmlab/water.h"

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

static Params four_materials() {
    return make_params({0.8f, 0.6f, 0.8f}, 0.05f,
                       std::vector<Material>{make_sand(), make_snow(), make_mud(), make_water()});
}
// A column with one layer of each material.
static void fill_layers(Particles& q, const Params& p) {
    for (int m = 0; m < 4; ++m) fill_box(q, p, {0.3f, 0.1f * m, 0.3f}, {0.2f, 0.1f, 0.2f}, 7 + m, m);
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
    const Material p = make_sand(1e6f, 0.3f, 35);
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
        const double mass = p.volume * p.materials[q.material[i]].density;
        const double x[3] = {q.x[i].x, q.x[i].y, q.x[i].z}, v[3] = {q.v[i].x, q.v[i].y, q.v[i].z};
        for (int a = 0; a < 3; ++a) {
            const int b = (a + 1) % 3, c = (a + 2) % 3;
            P[a] += mass * v[a];
            L[a] += mass * (x[b] * v[c] - x[c] * v[b] + D * (q.C[i].m[c][b] - q.C[i].m[b][c]));
        }
    }
}

static void test_conservation() {
    Params p = make_params({1, 1, 1}, 0.05f, make_sand(1e6f, 0.3f, 35));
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
    s->advance(0, 0.05);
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
    g->advance(0, 0.1);
    g->download(f);
    momentum(p, f, P1, L1);
    const double v = P1[1] / (p.volume * p.materials[0].density * f.size());
    check(std::fabs(v + 0.981) < 1e-3, "free-fall speed after 0.1 s", v);
}

struct Pile { double runout, height; };
static Pile collapse(float dx, float friction, Particles* final = nullptr) {
    const Params p = make_params({1.6f, 0.6f, 1.6f}, dx, make_sand(1e6f, 0.3f, friction));
    Particles q;
    fill_box(q, p, {0.6f, 0, 0.6f}, {0.4f, 0.4f, 0.4f}, 731);
    auto s = make(p);
    s->upload(q);
    s->advance(0, 1.0);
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

static Mesh sphere_mesh(float r, int n) {
    Mesh m;
    for (int j = 0; j <= n; ++j)
        for (int i = 0; i < 2 * n; ++i) {
            const double a = 3.14159265358979 * j / n, b = 3.14159265358979 * i / n;
            m.vertices.push_back({(float)(r * std::sin(a) * std::cos(b)), (float)(r * std::cos(a)),
                                  (float)(r * std::sin(a) * std::sin(b))});
        }
    for (int j = 0; j < n; ++j)
        for (int i = 0; i < 2 * n; ++i) {
            const int a = j * 2 * n + i, b = j * 2 * n + (i + 1) % (2 * n);
            m.indices.insert(m.indices.end(), {a, b, a + 2 * n, b, b + 2 * n, a + 2 * n});
        }
    return m;
}

static Mesh box_mesh(Vec3 h) {
    Mesh m;
    for (int i = 0; i < 8; ++i)
        m.vertices.push_back({i & 1 ? h.x : -h.x, i & 2 ? h.y : -h.y, i & 4 ? h.z : -h.z});
    m.indices = {0, 2, 1, 1, 2, 3, 4, 5, 6, 5, 7, 6, 0, 1, 4, 1, 5, 4,
                 2, 6, 3, 3, 6, 7, 0, 4, 2, 2, 4, 6, 1, 3, 5, 3, 7, 5};
    return m;
}

static Collider moving_ball(float dx) {
    Collider c = make_collider(sphere_mesh(0.12f, 24), dx);
    const float s = std::sin(0.25f), w = std::cos(0.25f);
    c.motion = {{0, {0.2f, 0.15f, 0.4f}, {0, 0, 0, 1}}, {0.1, {0.35f, 0.15f, 0.4f}, {0, 0, s, w}}};
    return c;
}

static void test_sdf() {
    const float r = 0.2f, h = 0.02f;
    Collider c = make_collider(sphere_mesh(r, 48), h);
    const float s = std::sqrt(0.5f);  // 90 degrees about z in 0.5 s, moving at 0.4 m/s
    c.motion = {{0, {1, 0, 0}, {0, 0, 0, 1}}, {0.5, {1.2f, 0, 0}, {0, 0, s, s}}};
    const ColliderView v = c.view(0.2, 0.05);
    std::mt19937 rng(4);
    std::uniform_real_distribution<float> d(-0.27f, 0.27f);
    double worst = 0, tilt = 0;
    for (int i = 0; i < 20000; ++i) {
        const Vec3 l = {d(rng), d(rng), d(rng)};
        const double exact = length(l) - r;
        if (std::fabs(exact) > 2 * h) continue;
        Vec3 n;
        worst = std::max(worst, std::fabs(sample(v, v.T + l, n) - exact));
        tilt = std::max(tilt, 1.0 - dot(n, l) / length(l));
    }
    check(worst < 0.1 * h, "sphere SDF error (m)", worst);
    check(tilt < 0.02, "sphere SDF normal error (1 - cos)", tilt);
    const double spin = std::fabs(v.omega.z - 3.14159265) + std::fabs(v.v.x - 0.4) + std::fabs(v.T.x - 1.1);
    check(spin < 1e-3, "collider pose and velocity error", spin);
}

// Rigid bodies and the material push each other (docs/theory/04).
static void test_bodies() {
    const float r = 0.1f, pi = 3.14159265f;
    RigidBody ball = make_body(sphere_mesh(r, 48), 0.02f, 2000);
    const double mass = 2000 * 4.0 / 3 * pi * r * r * r, inertia = 0.4 * mass * r * r;
    check(std::fabs(ball.mass / mass - 1) < 0.01, "sphere mass from the mesh", ball.mass / mass);
    check(std::fabs(ball.inertia.m[1][1] / inertia - 1) < 0.02, "sphere inertia from the mesh",
          ball.inertia.m[1][1] / inertia);

    // A spinning ball thrown into a floating block: nothing may be created.
    Params p = make_params({1, 1, 1}, 0.04f, make_sand(4e5f, 0.3f, 35));
    p.walls = 0;
    p.gravity = {0, 0, 0};
    Particles q;
    fill_box(q, p, {0.4f, 0.36f, 0.36f}, {0.24f, 0.28f, 0.28f}, 9);
    ball.x = {0.27f, 0.53f, 0.5f};
    ball.v = {2, 0, 0};
    ball.spin({0, 0, 8});
    auto total = [&](const Particles& g, const RigidBody& b, double P[3], double L[3]) {
        momentum(p, g, P, L);
        const double v[3] = {b.v.x, b.v.y, b.v.z}, x[3] = {b.x.x, b.x.y, b.x.z}, own[3] = {b.L.x, b.L.y, b.L.z};
        for (int a = 0; a < 3; ++a) {
            const int i = (a + 1) % 3, j = (a + 2) % 3;
            P[a] += b.mass * v[a];
            L[a] += b.mass * (x[i] * v[j] - x[j] * v[i]) + own[a];
        }
    };
    double P0[3], L0[3], P1[3], L1[3];
    total(q, ball, P0, L0);
    auto s = make(p);
    s->set_bodies({ball});
    s->upload(q);
    s->advance(0, 0.15);
    s->download(q);
    total(q, s->bodies()[0], P1, L1);
    double dp = 0, dl = 0, sp = 0, sl = 0;
    for (int a = 0; a < 3; ++a) {
        dp += std::fabs(P1[a] - P0[a]); sp += std::fabs(P0[a]);
        dl += std::fabs(L1[a] - L0[a]); sl += std::fabs(L0[a]);
    }
    const double kept = s->bodies()[0].v.x / 2;
    check(kept < 0.9, "the ball is slowed by the sand (speed share)", kept);
    check(dp / sp < 1e-4, "momentum shared with a body, drift", dp / sp);
    check(dl / sl < 1e-2, "angular momentum shared with a body, drift", dl / sl);

    // Balls laid on a bed: the heavy one sinks deeper, the light one must rest
    // on top without ringing even though grains outweigh it.
    const Params bed = make_params({0.8f, 0.5f, 0.8f}, 0.04f, make_sand(4e5f, 0.3f, 33));
    Particles sand;
    fill_box(sand, bed, {0, 0, 0}, {0.8f, 0.2f, 0.8f}, 12);
    float height[2], speed[2];
    const float density[2] = {100, 6000};
    for (int i = 0; i < 2; ++i) {
        RigidBody b = make_body(sphere_mesh(r, 32), 0.02f, density[i]);
        b.x = {0.4f, 0.2f + r, 0.4f};
        auto t = make(bed);
        t->set_bodies({b});
        t->upload(sand);
        t->advance(0, 0.8);
        height[i] = t->bodies()[0].x.y;
        speed[i] = length(t->bodies()[0].v);
    }
    std::printf("      center after 0.8 s: light %.3f, heavy %.3f m (surface 0.2, radius %.2f)\n",
                height[0], height[1], r);
    check(height[0] - height[1] > 0.03f, "the heavy ball sinks deeper (m)", height[0] - height[1]);
    check(height[0] > 0.2f + 0.5f * r, "the light ball stays on the surface (m)", height[0]);
    check(speed[0] < 0.05f && speed[1] < 0.15f, "both balls come to rest (m/s)", std::max(speed[0], speed[1]));
}

// The sparse layout must reproduce the dense grid exactly.
static void test_sparse() {
    const Params p = four_materials();
    Particles q, a, b;
    fill_layers(q, p);
    for (int sparse = 0; sparse < 2; ++sparse) {
        auto s = make_cpu_solver(p, sparse == 1);
        s->set_colliders({moving_ball(p.dx)});
        s->upload(q);
        s->advance(0, 0.1);
        s->download(sparse ? b : a);
    }
    const bool same = !std::memcmp(a.x.data(), b.x.data(), a.size() * sizeof(Vec3)) &&
                      !std::memcmp(a.F.data(), b.F.data(), a.size() * sizeof(Mat3));
    check(same, "sparse grid equals dense grid", same);
}

static void test_colliders() {
    // A plate sweeps a pile sideways: nothing may stay inside or behind it.
    const float dx = 0.04f;
    const Params p = make_params({1.6f, 0.6f, 0.4f}, dx, make_sand(1e6f, 0.3f, 35));
    Particles q;
    fill_box(q, p, {0.4f, 0, 0}, {0.3f, 0.2f, 0.4f}, 5);
    Collider plate = make_collider(box_mesh({0.08f, 0.4f, 0.4f}), dx / 2);
    plate.motion = {{0, {0.24f, 0.3f, 0.2f}, {0, 0, 0, 1}}, {0.5, {0.74f, 0.3f, 0.2f}, {0, 0, 0, 1}}};
    auto s = make(p);
    s->set_colliders({plate});
    s->upload(q);
    s->advance(0, 0.5);
    s->download(q);
    float back = 10;
    for (Vec3 x : q.x) back = std::min(back, x.x);
    check(back > 0.82f - 0.25f * dx, "plate face at 0.82 m, rearmost grain (m)", back);

    // Sand resting on a slow, rough conveyor is carried along with it.
    Particles r;
    fill_box(r, p, {0.4f, 0.2f, 0.12f}, {0.16f, 0.08f, 0.16f}, 6);
    Collider belt = make_collider(box_mesh({0.4f, 0.1f, 0.2f}), dx / 2);
    belt.friction = 0.9f;
    belt.motion = {{0, {0.5f, 0.1f, 0.2f}, {0, 0, 0, 1}}, {1.0, {0.8f, 0.1f, 0.2f}, {0, 0, 0, 1}}};
    auto b = make(p);
    b->set_colliders({belt});
    b->upload(r);
    b->advance(0, 0.6);
    b->download(r);
    double mean = 0;
    for (Vec3 v : r.v) mean += v.x / r.size();
    check(std::fabs(mean - 0.3) < 0.03, "sand speed on a 0.3 m/s conveyor", mean);
}

// Steady simple shear must give the Bingham law, stress = yield + viscosity * rate.
static void test_mud_flow() {
    const Material p = make_mud(200, 20);
    const float rate = 5, dt = 1e-4f;
    Mat3 F = identity3(), tau = zero3(), C = zero3(), A = identity3();
    C.m[0][1] = rate;
    A.m[0][1] = rate * dt;
    float state = 0;
    for (int i = 0; i < 5000; ++i) {
        F = mul(A, F);
        tau = update_stress(p, C, dt, F, state);
    }
    check(std::fabs(tau.m[0][1] - 300) < 3, "mud stress in steady shear, 300 Pa expected", tau.m[0][1]);
}

static void test_materials() {
    // Water settles to a level pool that keeps its volume.
    {
        Params p = make_params({0.6f, 0.6f, 0.3f}, 0.03f, make_water());
        p.wall_friction = 0;
        Particles q;
        fill_box(q, p, {0, 0, 0}, {0.3f, 0.36f, 0.3f}, 8);
        auto s = make(p);
        s->upload(q);
        s->advance(0, 5);
        s->download(q);
        double left = 0, right = 0, mean = 0;
        int nl = 0, nr = 0;
        for (Vec3 x : q.x) {
            mean += x.y / q.size();
            if (x.x < 0.15f) { left += x.y; ++nl; }
            if (x.x > 0.45f) { right += x.y; ++nr; }
        }
        check(std::fabs(mean / 0.09 - 1) < 0.08, "pool center height, 0.09 m expected", mean);
        check(std::fabs(left / nl - right / nr) < 0.01, "pool level difference (m)", left / nl - right / nr);
    }
    // The same column in each solid: water-like flow is excluded, and mud with
    // a yield stress above the load stands while weak mud slumps.
    auto height = [](Material m) {
        const Params p = make_params({1.2f, 0.6f, 1.2f}, 0.04f, m);
        Particles q;
        fill_box(q, p, {0.48f, 0, 0.48f}, {0.24f, 0.4f, 0.24f}, 9);
        auto s = make(p);
        s->upload(q);
        s->advance(0, 0.6);
        s->download(q);
        std::vector<float> h;
        for (Vec3 x : q.x) h.push_back(x.y);
        std::sort(h.begin(), h.end());
        return (double)h[h.size() * 98 / 100];
    };
    const double sand = height(make_sand()), snow = height(make_snow());
    const double weak = height(make_mud(100, 10)), stiff = height(make_mud(8000, 10));
    std::printf("      column height: sand %.3f, snow %.3f, mud 100 Pa %.3f, mud 8 kPa %.3f m\n",
                sand, snow, weak, stiff);
    check(snow > sand + 0.05, "snow stands higher than sand", snow - sand);
    check(stiff > 0.37 && weak < 0.25, "mud yield stress decides the slump", stiff - weak);

    // Materials meet on the grid: momentum is exchanged but not lost.
    Params p = make_params({1.2f, 0.6f, 0.6f}, 0.04f,
                           std::vector<Material>{make_sand(), make_snow(), make_mud(), make_water()});
    p.walls = 0;
    p.gravity = {0, 0, 0};
    Particles q;
    for (int m = 0; m < 4; ++m)
        fill_box(q, p, {0.2f + 0.2f * m, 0.2f, 0.2f}, {0.16f, 0.16f, 0.16f}, 20 + m, m);
    for (size_t i = 0; i < q.size(); ++i) q.v[i] = {2 - 1.3f * q.material[i], 0.1f, 0};
    double P0[3], L0[3], P1[3], L1[3];
    momentum(p, q, P0, L0);
    const std::vector<int> before = q.material;
    auto s = make(p);
    s->upload(q);
    s->advance(0, 0.1);
    s->download(q);
    momentum(p, q, P1, L1);
    double drift = 0, size = 0, slowest = 1e9;
    for (int a = 0; a < 3; ++a) { drift += std::fabs(P1[a] - P0[a]); size += std::fabs(P0[a]); }
    for (size_t i = 0; i < q.size(); ++i)
        if (q.material[i] == 0) slowest = std::min(slowest, (double)q.v[i].x);
    check(drift / size < 1e-4 && before == q.material, "momentum drift in a four-material hit", drift / size);
    check(slowest < 1.5, "sand is slowed by what it hits (m/s)", slowest);
}

static void test_water() {
    const Params p = make_params({0.8f, 0.4f, 0.4f}, 0.04f, make_sand());
    std::vector<Vec3> push;
    std::vector<float> immersed;
    // Drag alone: what the water loses is what the sand is told to gain.
    {
        Water w(p.size, 0.04f, false);
        w.gravity = {0, 0, 0};
        w.iterations = 0;
        w.fill_box({0.2f, 0.08f, 0.08f}, {0.32f, 0.2f, 0.2f}, {2, 0.3f, -0.4f}, 1);
        Particles q;
        fill_box(q, p, {0.32f, 0.12f, 0.08f}, {0.12f, 0.2f, 0.2f}, 2);
        const float dt = 0.004f;
        double before[3] = {0, 0, 0}, after[3] = {0, 0, 0}, error = 0, gain = 0;
        auto sum = [&](double* s) {
            for (const WaterParticle& d : w.particles()) { s[0] += d.v.x; s[1] += d.v.y; s[2] += d.v.z; }
            for (int a = 0; a < 3; ++a) s[a] *= w.particle_mass();
        };
        sum(before);
        w.step(dt, p, q, push, immersed);
        sum(after);
        const double m = p.volume * p.materials[0].density;
        double given[3] = {0, 0, 0};
        for (Vec3 a : push) { given[0] += m * a.x * dt; given[1] += m * a.y * dt; given[2] += m * a.z * dt; }
        for (int a = 0; a < 3; ++a) { error += std::fabs(before[a] - after[a] - given[a]); gain += std::fabs(given[a]); }
        check(gain > 0.1 && error / gain < 1e-3, "drag returns the water's momentum to the sand", error / gain);
    }
    // A dam break settles to a level pool of the same volume.
    {
        Water w({0.8f, 0.4f, 0.2f}, 0.04f, false);
        w.fill_box({0, 0, 0}, {0.4f, 0.24f, 0.2f}, {0, 0, 0}, 3);
        const Particles none;
        for (int i = 0; i < 1600; ++i) w.step(0.005f, p, none, push, immersed);
        double mean = 0;
        for (const WaterParticle& d : w.particles()) mean += d.x.y / w.particles().size();
        check(std::fabs(mean - 0.06) < 0.008, "FLIP pool center height, 0.06 m expected", mean);
        check(w.max_speed() < 0.35, "FLIP pool comes to rest (m/s)", w.max_speed());
    }
    // Still water over and inside a sand bed pushes the grains up by buoyancy
    // alone: 0.6 * 1000 / 1600 * g = 3.68 m/s^2.
    {
        Water w({0.4f, 0.4f, 0.2f}, 0.04f, false);
        w.fill_box({0, 0, 0}, {0.4f, 0.24f, 0.2f}, {0, 0, 0}, 8);
        const Params b = make_params({0.4f, 0.4f, 0.2f}, 0.04f, make_sand());
        Particles q;
        fill_box(q, b, {0, 0, 0}, {0.4f, 0.12f, 0.2f}, 6);
        for (int i = 0; i < 600; ++i) w.step(0.005f, b, q, push, immersed);
        double up = 0, side = 0;
        int count = 0;
        for (size_t i = 0; i < q.size(); ++i) {
            if (q.x[i].y > 0.08f || q.x[i].y < 0.04f) continue;
            up += push[i].y; side += std::fabs(push[i].x); ++count;
        }
        up /= count; side /= count;
        check(std::fabs(up - 3.68) < 0.8, "buoyancy of submerged sand (m/s^2)", up);
        check(side < 0.8, "no sideways push in still water (m/s^2)", side);
    }
    // Water behind a sand dike seeps through: some gets across, far less than
    // without the dike.
    {
        auto across = [](bool dike) {
            const Params b = make_params({0.8f, 0.4f, 0.2f}, 0.04f, make_sand());
            Particles q;
            if (dike) fill_box(q, b, {0.32f, 0, 0}, {0.12f, 0.32f, 0.2f}, 6);
            Water w(b.size, 0.04f, false);
            w.fill_box({0, 0, 0}, {0.32f, 0.24f, 0.2f}, {0, 0, 0}, 3);
            std::vector<Vec3> a;
            std::vector<float> wet;
            for (int i = 0; i < 200; ++i) w.step(0.005f, b, q, a, wet);
            double n = 0;
            for (const WaterParticle& d : w.particles()) n += d.x.x > 0.44f;
            return n / w.particles().size();
        };
        const double open = across(false), held = across(true);
        std::printf("      share past the dike after 1 s: %.3f, without it %.3f\n", held, open);
        check(held > 0.005 && held < 0.6 * open, "water seeps through a sand dike", held);
    }
    // Damp sand stands as a wall; dry and flooded sand does not.
    auto height = [](float dampness) {
        Material m = make_sand();
        m.cohesion = 2000;
        const Params b = make_params({0.8f, 0.4f, 0.4f}, 0.03f, m);
        Particles q;
        fill_box(q, b, {0.33f, 0, 0.12f}, {0.15f, 0.27f, 0.15f}, 4);
        auto s = make(b);
        s->upload(q);
        s->set_coupling({}, std::vector<float>(q.size(), dampness));
        s->advance(0, 0.5);
        s->download(q);
        std::vector<float> h;
        for (Vec3 x : q.x) h.push_back(x.y);
        std::sort(h.begin(), h.end());
        return (double)h[h.size() * 98 / 100];
    };
    const double dry = height(0), damp = height(0.25f), flooded = height(1);
    std::printf("      wall height: dry %.3f, damp %.3f, flooded %.3f m\n", dry, damp, flooded);
    check(damp > 0.24 && dry < 0.2 && flooded < 0.2, "only damp sand holds a wall", damp - dry);
}

static void test_checkpoint() {
    State s;
    s.params = four_materials();
    fill_layers(s.particles, s.params);
    auto a = make_cpu_solver(s.params);
    a->upload(s.particles);
    a->advance(0, 0.05);
    a->download(s.particles);
    s.frame = 3;
    save_checkpoint("test_state.mpm", s);
    a->advance(0, 0.05);
    Particles expected, got;
    a->download(expected);
    const State r = load_checkpoint("test_state.mpm");
    auto b = make_cpu_solver(r.params);
    b->upload(r.particles);
    b->advance(0, 0.05);
    b->download(got);
    std::remove("test_state.mpm");
    const bool same = r.frame == 3 && got.size() == expected.size() &&
        !std::memcmp(got.x.data(), expected.x.data(), got.size() * sizeof(Vec3)) &&
        !std::memcmp(got.F.data(), expected.F.data(), got.size() * sizeof(Mat3));
    check(same, "CPU resume is bit-exact", same);
}

static void test_cuda_matches_cpu() {
    const Params p = four_materials();
    Particles q, a, b;
    fill_layers(q, p);
    auto c = make_cpu_solver(p);
    auto g = make_cuda_solver(p);
    const Collider ball = moving_ball(p.dx);
    c->set_colliders({ball}); g->set_colliders({ball});
    c->upload(q); g->upload(q);
    c->advance(0, 0.05); g->advance(0, 0.05);
    c->download(a); g->download(b);
    double worst = 0;
    for (size_t i = 0; i < a.size(); ++i) worst = std::max(worst, (double)length(a.x[i] - b.x[i]));
    check(worst < 0.01 * p.dx, "CUDA vs CPU position difference (m)", worst);
}

static void test_exchange() {
    Params p = make_params({.2f,.2f,.2f}, .01f, make_snow());
    p.gravity = {};
    auto solver = use_cuda ? make_cuda_solver(p) : make_cpu_solver(p);
    Particles q;
    q.add({.1f,.1f,.1f}, {});
    q.add({.1f,.1f,.1f}, {});
    solver->upload(q);
    solver->step(0, 1e-5f);
    solver->exchange({.5f,1.5f}, {{1,0,0},{-1,0,0}});
    float ref = solver->max_signal();
    solver->snow_fast_path(true);
    check(solver->max_signal()==ref, "warp signal with partial warp", ref);
    solver->step(1e-5,1e-5f);
    solver->download(q);
    check(std::abs(q.v[0].x+.5f)<1e-5f && std::abs(q.v[1].x+.5f)<1e-5f, "unequal mass exchange", q.v[0].x);
}

static void test_schedule() {
    auto p = make_params({.24f, .16f, .16f}, .01f, make_snow(35000, .2f, 150));
    p.gravity = {};
    Particles q, ref;
    for (int j = 0; j < 37; ++j)
        q.add({.032f + .004f * (j % 6), .056f + .004f * (j / 6), .081f}, {1.6f, 0, 0});
    for (int mode = 0; mode < 7; ++mode) {
        auto s = make_cuda_solver(p);
        s->snow_fast_path(true);
        s->snow_schedule(mode >= 4 || (mode & 1), mode >= 4 || (mode & 2));
        if (mode >= 4)
            s->snow_pipeline(mode != 5, mode != 4);
        for (int run = 0; run < 2; ++run) {
            s->upload(q);
            int steps = s->advance(0, .023);
            if (mode >= 4) {
                Particles part;
                s->download(part);
                s->exchange(std::vector<float>(q.size(), 1), part.v);
            }
            steps += s->advance(.023, .037);
            auto stats = s->schedule_stats();
            if (mode >= 4 || (mode & 1))
                check(stats.batches > 0 && stats.batches < steps, "batch completion reads", stats.batches);
            if (mode >= 4 || (mode & 2))
                check(stats.inserted > stats.removed && stats.removed > 0 &&
                          stats.active_sum > stats.inserted,
                      "incremental retirement of vacated blocks", stats.removed);
            Particles end;
            s->download(end);
            if (!mode && !run)
                ref = end;
            float peak = 0;
            for (size_t i = 0; i < q.size(); ++i) {
                float d = length(end.x[i] - ref.x[i]);
                peak = std::isfinite(d) ? std::max(d, peak) : 1.f;
            }
            check(peak < .0001f, "schedule crossing blocks and reupload", peak);
        }
    }
}

int main(int argc, char **argv) {
    use_cuda = argc > 1 && std::string(argv[1]) == "cuda";
    try {
        if (!use_cuda) { test_svd(); test_projection(); test_sdf(); test_mud_flow(); test_water(); test_checkpoint(); test_sparse(); }
        if(use_cuda)test_schedule();
        test_exchange();
        test_conservation();
        test_materials();
        test_colliders();
        test_bodies();
        test_collapse();
        if (use_cuda) test_cuda_matches_cpu();
    } catch (const std::exception& e) {
        std::printf("FAIL  %s\n", e.what());
        return 1;
    }
    return failures ? 1 : 0;
}
