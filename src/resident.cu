#include "cuda_buffer.h"
#include "mpmlab/powder.h"
#include "snow_bed.h"
#include <fstream>
namespace mpm {
namespace {
constexpr int capacity = 16384, records = 65536;
struct Parcel {
    Flake f;
    int key, born;
    float m;
};
struct Ledger {
    int count, rows, error, clear[82];
    double emitted, landed, escaped, air, deposited, removed, dm, dp, impulse;
};
struct Child {
    float t, x, y, z, m;
};
struct Surface {
    Skin skin;
    float loose, bound;
    Transfer flux;
};
using Key = unsigned long long;
struct PowderState {
    Ledger *l;
    Key *top;
    Surface *u;
    Parcel *p;
    Frame *b;
    Child *out;
};
__device__ int cell(Vec3 x) { return min(max(int(x.x * 125), 0), 49) + 50 * min(max(int(x.z * 125), 0), 39); }
__global__ void highest(PowderState d, ParticleView q, int n) {
    int j = thread_id();
    if (j >= n)
        return;
    Vec3 x = q.x[j];
    if (!isfinite(x.x + x.y + x.z + q.state[j])) {
        atomicExch(&d.l->error, 1);
        return;
    }
    // Encode ordered float height and reverse storage index for ties.
    unsigned bits = __float_as_uint(x.y);
    bits ^= (bits >> 31) ? ~0u : 0x80000000u;
    atomicMax(d.top + cell(x), (Key(bits) << 32) | ~unsigned(j));
}
__global__ void columns(PowderState d, ParticleView q, int k) {
    int i = thread_id();
    if (i >= 2000 || !d.top[i])
        return;
    int j = ~unsigned(d.top[i]);
    auto &a = q.C[j].m;
    float r = 0;
    for (int u = 0; u < 3; u++)
        for (int v = 0; v < 3; v++) {
            float t = .5f * (a[u][v] + a[v][u]);
            r += t * t;
        }
    d.b[k].col[i] = {q.x[j], q.v[j], -q.state[j], sqrtf(r)};
}
__device__ void deposit(PowderState d, int i, double m, Vec3 v) {
    if (!d.top[i]) {
        int nearest = -1, best = INT_MAX;
        for (int j = 0; j < 2000; j++)
            if (d.top[j]) {
                int x = j % 50 - i % 50, z = j / 50 - i / 50;
                if (x * x + z * z < best) {
                    best = x * x + z * z;
                    nearest = j;
                }
            }
        if (nearest < 0) {
            atomicExch(&d.l->error, 2);
            return;
        }
        i = nearest;
    }
    m = m * .008 * .008;
    auto &f = d.u[i].flux;
    atomicAdd(&f.mass, m);
    atomicAdd(f.p, m * v.x);
    atomicAdd(f.p + 1, m * v.y);
    atomicAdd(f.p + 2, m * v.z);
    atomicAdd(&d.l->impulse, fabs(m) * length(v));
}
__global__ void fly(PowderState d, int k, float h, int sub, const ColliderView *motion) {
    int j = thread_id();
    if (j >= d.l->count || !d.p[j].m)
        return;
    auto &p = d.p[j];
    for (int s = 1; s <= sub; s++) {
        p.f.step(h, 200.f * 1e-6f, wind_sample(p.key, k, s), true, .28f);
        auto &x = p.f.x;
        if (x.x < 0 || x.z < 0 || x.x >= .4f || x.z >= .32f || x.y > .18f) {
            atomicAdd(&d.l->escaped, double(p.m));
            p.m = 0;
            return;
        }
        auto &view = motion[s - 1];
        Vec3 normal;
        float gap = sample(view, x, normal);
        if (gap < 0)
            p.f.contact(gap, normal, view.v);
        int i = cell(x);
        float a = d.b[k - 1].col[i].x.y;
        if (x.y > a + (d.b[k].col[i].x.y - a) * s / sub)
            continue;
        deposit(d, i, p.m, p.f.v);
        atomicAdd(&d.u[i].loose, p.m);
        atomicAdd(&d.l->landed, double(p.m));
        p.m = 0;
        return;
    }
}
__global__ void emit(PowderState d, int k, float dt, ColliderView view) {
    int i = thread_id();
    if (i >= 2000)
        return;
    auto &b = d.b[k];
    auto &c = b.col[i];
    auto &t = d.u[i];
    auto &u = t.skin;
    float loss = u.fracture(c.rate, c.compaction, dt);
    u.heal(dt, true);
    float amount = t.loose * (1 - expf(-dt * (1 + 5 * u.peak) / .35f));
    t.loose -= amount;
    t.bound += amount;
    Vec3 normal;
    if (b.t <= .65 || b.t > .71 || loss <= 0 || length(c.v) < .18f || c.x.y > .056f ||
        sample(view, c.x, normal) < .0005f)
        return;
    float m = fminf(u.loose, .03f * loss * .5f);
    if (m <= 1e-9f)
        return;
    int slot = atomicAdd(&d.l->count, 4);
    if (slot + 4 > capacity) {
        atomicExch(&d.l->error, 3);
        return;
    }
    u.loose -= m;
    u.missing += m;
    atomicAdd(&d.l->emitted, double(m));
    for (int r = 0; r < 4; r++) {
        Vec3 v = eject(c.v, r);
        deposit(d, i, -m * .25f, v);
        d.p[slot + r] = {{c.x + Vec3{0, .0004f, 0}, v, {}}, (k * 2000 + i) * 4 + r, k, m * .25f};
    }
}
__global__ void feedback(PowderState d, ParticleView q, float *scale, double m0) {
    int i = thread_id();
    if (i >= 2000)
        return;
    auto &f = d.u[i].flux;
    if (!f.mass && !f.p[0] && !f.p[1] && !f.p[2])
        return;
    int j = ~unsigned(d.top[i]);
    float &w = scale[q.id[j]];
    double dm, dp;
    if (!mix_powder(w, q.v[j], m0, f.mass, f.p, dm, dp)) {
        atomicExch(&d.l->error, 4);
        return;
    }
    atomicAdd(&d.l->dm, dm);
    atomicAdd(&d.l->dp, dp);
    f = Transfer{};
}
__global__ void audit(PowderState d) {
    int i = thread_id();
    if (i >= 2000)
        return;
    const auto &t = d.u[i];
    const auto &s = t.skin;
    if (!(fabsf(s.bond * .03f + s.loose + s.missing - .03f) <= 1e-6f))
        atomicExch(&d.l->error, 6);
    atomicAdd(&d.l->deposited, double(t.bound + t.loose));
    atomicAdd(&d.l->removed, double(s.missing));
}
__global__ void record(PowderState d, int k, ColliderView view, bool last) {
    int i = thread_id();
    if (i >= d.l->count || !d.p[i].m)
        return;
    auto &p = d.p[i];
    auto x = p.f.x;
    Vec3 normal;
    float dist = sample(view, x, normal);
    if (x.y > .056f && x.y < .172f && x.x > .008f && x.x < .392f && x.z > .008f && x.z < .312f &&
        p.f.v.y > .05f && dist > .008f)
        atomicAdd(d.l->clear + k, 1);
    if (last)
        atomicAdd(&d.l->air, double(p.m));
    auto &b = d.b[k];
    float a = stokes_spread(float(b.t - d.b[p.born].t), 200.f * 1e-6f, dist, x.y - b.col[cell(x)].x.y);
    int row = atomicAdd(&d.l->rows, 1);
    if (row >= records) {
        atomicExch(&d.l->error, 5);
        return;
    }
    for (int j = 0; j < 8; j++)
        d.out[8 * row + j] = {float(b.t), x.x + (j & 1 ? a : -a), x.y + (j & 2 ? a : -a),
                              x.z + (j & 4 ? a : -a), p.m * 64e-6f / 8};
}
} // namespace

void resident_powder(SnowBed &bed, std::vector<Frame> &frames, const std::string &label) {
    auto start = Clock::now();
    if (frames.size() != 82)
        throw std::invalid_argument("expected snow observation schedule");
    Buffer<Ledger> l;
    Buffer<Key> top;
    Buffer<Surface> u;
    Buffer<Parcel> p;
    Buffer<Frame> b;
    Buffer<Child> out;
    Buffer<float> phi;
    Buffer<ColliderView> path;
    l.resize(1);
    l.fill_bytes(0);
    top.resize(2000);
    u.put(std::vector<Surface>(2000));
    p.resize(capacity);
    b.put(frames);
    out.resize(records * 8);
    phi.put(bed.foot.phi);
    PowderState d{l.data, top.data, u.data, p.data, b.data, out.data};
    bed.solver->exchange(bed.scale, bed.q.v);
    std::vector<ColliderView> views;
    for (int k = 1; k < 82; k++) {
        double t = frames[k - 1].t;
        float dt = float(frames[k].t - t);
        int sub = int(std::round(dt * 960));
        float h = dt / sub;
        for (int s = 0; s < sub; s++) {
            auto view = bed.foot.view(t + s * h, h);
            view.phi = phi.data;
            views.push_back(view);
        }
    }
    path.put(views);
    int offset = 0;
    for (int k = 0; k < 82; k++) {
        double t = k ? frames[k - 1].t : 0;
        double delta = frames[k].t - t;
        auto now = Clock::now();
        if (k)
            bed.steps += bed.solver->advance(t, delta);
        bed.solve += std::chrono::duration<double>(Clock::now() - now).count();
        float *scale;
        auto q = bed.solver->snow_device_view(scale);
        top.fill_bytes(0);
        highest<<<groups(bed.q.size()), GROUP>>>(d, q, int(bed.q.size()));
        columns<<<groups(2000), GROUP>>>(d, q, k);
        if (!k)
            continue;
        float dt = float(delta);
        int sub = int(std::round(dt * 960));
        auto view = bed.foot.view(t, dt);
        view.phi = phi.data;
        fly<<<groups(capacity), GROUP>>>(d, k, dt / sub, sub, path.data + offset);
        offset += sub;
        emit<<<groups(2000), GROUP>>>(d, k, dt, view);
        feedback<<<groups(2000), GROUP>>>(d, q, scale,
                                          double(bed.params.volume) * bed.params.materials[0].density);
        record<<<groups(capacity), GROUP>>>(d, k, view, k == 81);
        check(cudaGetLastError(), "powder exchange");
    }
    audit<<<groups(2000), GROUP>>>(d);
    Ledger s;
    check(cudaMemcpy(&s, l.data, sizeof(s), cudaMemcpyDeviceToHost), "ledger");
    if (s.error || !(fabs(s.deposited - s.landed) + fabs(s.removed - s.emitted) <= 1e-5 * s.emitted) ||
        !(fabs(s.emitted - s.landed - s.escaped - s.air) < 1e-8))
        throw std::runtime_error("powder ledger or capacity " + std::to_string(s.error));
    b.get(frames);
    std::vector<Child> children(8 * s.rows);
    check(cudaMemcpy(children.data(), out.data, children.size() * sizeof(Child), cudaMemcpyDeviceToHost),
          "children");
    std::ofstream file("build/" + label + ".flakes", std::ios::binary);
    file.exceptions(std::ios::failbit | std::ios::badbit);
    file.write((char *)children.data(), children.size() * sizeof(Child));
    file.close();
    bed.residualM = s.dm;
    bed.residualP = s.dp;
    bed.impulse = s.impulse;
    bed.report(frames.back(), std::chrono::duration<double>(Clock::now() - start).count(), s.emitted,
               s.landed, *std::max_element(s.clear, s.clear + 82));
}
} // namespace mpm
