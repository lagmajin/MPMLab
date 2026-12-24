#include "mpmlab/mesh.h"

#include <algorithm>
#include <cmath>
#include <fstream>
#include <sstream>
#include <stdexcept>

namespace mpm {

Mesh load_obj(const std::string& path) {
    std::ifstream in(path);
    if (!in) throw std::runtime_error("cannot open " + path);
    Mesh m;
    std::string line, word;
    while (std::getline(in, line)) {
        std::istringstream s(line);
        s >> word;
        if (!s) continue;
        if (word == "v") {
            Vec3 v;
            if (!(s >> v.x >> v.y >> v.z)) throw std::runtime_error("bad vertex in " + path);
            m.vertices.push_back(v);
        } else if (word == "f") {
            std::vector<int> face;
            while (s >> word) {
                int i = std::stoi(word);
                i = i < 0 ? (int)m.vertices.size() + i : i - 1;
                if (i < 0 || i >= (int)m.vertices.size())
                    throw std::runtime_error("bad face index in " + path);
                face.push_back(i);
            }
            for (size_t k = 2; k < face.size(); ++k)
                m.indices.insert(m.indices.end(), {face[0], face[k - 1], face[k]});
        }
    }
    if (m.indices.empty()) throw std::runtime_error("no faces in " + path);
    return m;
}

namespace {

// Closest point on a triangle (Ericson, Real-Time Collision Detection).
Vec3 closest(Vec3 p, Vec3 a, Vec3 b, Vec3 c) {
    const Vec3 ab = b - a, ac = c - a, ap = p - a;
    const float d1 = dot(ab, ap), d2 = dot(ac, ap);
    if (d1 <= 0 && d2 <= 0) return a;
    const Vec3 bp = p - b;
    const float d3 = dot(ab, bp), d4 = dot(ac, bp);
    if (d3 >= 0 && d4 <= d3) return b;
    const float vc = d1 * d4 - d3 * d2;
    if (vc <= 0 && d1 >= 0 && d3 <= 0) return a + ab * (d1 / (d1 - d3));
    const Vec3 cp = p - c;
    const float d5 = dot(ab, cp), d6 = dot(ac, cp);
    if (d6 >= 0 && d5 <= d6) return c;
    const float vb = d5 * d2 - d1 * d6;
    if (vb <= 0 && d2 >= 0 && d6 <= 0) return a + ac * (d2 / (d2 - d6));
    const float va = d3 * d6 - d5 * d4;
    if (va <= 0 && d4 - d3 >= 0 && d5 - d6 >= 0)
        return b + (c - b) * ((d4 - d3) / ((d4 - d3) + (d5 - d6)));
    const float s = va + vb + vc;
    if (s <= 0) return a;  // degenerate triangle
    return a + ab * (vb / s) + ac * (vc / s);
}

float axis(Vec3 v, int a) { return a == 0 ? v.x : a == 1 ? v.y : v.z; }

}  // namespace

Collider make_collider(const Mesh& m, float spacing) {
    if (!(spacing > 0) || m.indices.empty()) throw std::invalid_argument("empty mesh or bad spacing");
    Collider c;
    c.h = spacing;
    c.band = 4 * spacing;
    Vec3 lo = m.vertices[m.indices[0]], hi = lo;
    for (int i : m.indices) {
        const Vec3 v = m.vertices[i];
        lo = {std::min(lo.x, v.x), std::min(lo.y, v.y), std::min(lo.z, v.z)};
        hi = {std::max(hi.x, v.x), std::max(hi.y, v.y), std::max(hi.z, v.z)};
        c.radius = std::max(c.radius, length(v));
    }
    const float pad = c.band + spacing;
    c.origin = lo - Vec3{pad, pad, pad};
    const int n[3] = {(int)std::ceil((hi.x - lo.x + 2 * pad) / spacing) + 1,
                      (int)std::ceil((hi.y - lo.y + 2 * pad) / spacing) + 1,
                      (int)std::ceil((hi.z - lo.z + 2 * pad) / spacing) + 1};
    const size_t total = (size_t)n[0] * n[1] * n[2];
    if (total > (1ull << 30)) throw std::runtime_error("collider SDF is too large; raise the spacing");
    c.nx = n[0]; c.ny = n[1]; c.nz = n[2];
    c.phi.assign(total, c.band);
    std::vector<unsigned char> votes(total, 0);
    const size_t stride[3] = {1, (size_t)n[0], (size_t)n[0] * n[1]};

    // crossings[axis] holds, per grid line along that axis, where it meets the mesh.
    std::vector<std::vector<float>> crossings[3];
    for (int a = 0; a < 3; ++a) crossings[a].resize((size_t)n[(a + 1) % 3] * n[(a + 2) % 3]);
    // Irrational offsets keep the lines off mesh edges and vertices.
    const double ou = 0.00137921, ov = 0.00091733;

    for (size_t t = 0; t < m.indices.size(); t += 3) {
        const Vec3 v[3] = {m.vertices[m.indices[t]] - c.origin, m.vertices[m.indices[t + 1]] - c.origin,
                           m.vertices[m.indices[t + 2]] - c.origin};
        int b0[3], b1[3];
        for (int a = 0; a < 3; ++a) {
            const float l = std::min({axis(v[0], a), axis(v[1], a), axis(v[2], a)});
            const float u = std::max({axis(v[0], a), axis(v[1], a), axis(v[2], a)});
            b0[a] = std::max(0, (int)std::floor((l - c.band) / spacing));
            b1[a] = std::min(n[a] - 1, (int)std::ceil((u + c.band) / spacing));
        }
        for (int k = b0[2]; k <= b1[2]; ++k)
            for (int j = b0[1]; j <= b1[1]; ++j)
                for (int i = b0[0]; i <= b1[0]; ++i) {
                    const Vec3 x = {i * spacing, j * spacing, k * spacing};
                    float& f = c.phi[i + stride[1] * j + stride[2] * k];
                    f = std::min(f, length(x - closest(x, v[0], v[1], v[2])));
                }
        for (int a = 0; a < 3; ++a) {
            const int u = (a + 1) % 3, w = (a + 2) % 3;
            double p[3][3];
            for (int q = 0; q < 3; ++q) {
                p[q][0] = axis(v[q], u) / spacing - ou;
                p[q][1] = axis(v[q], w) / spacing - ov;
                p[q][2] = axis(v[q], a) / spacing;
            }
            const double area = (p[1][0] - p[0][0]) * (p[2][1] - p[0][1]) -
                                (p[2][0] - p[0][0]) * (p[1][1] - p[0][1]);
            if (area == 0) continue;
            const int i0 = std::max(0, (int)std::ceil(std::min({p[0][0], p[1][0], p[2][0]})));
            const int i1 = std::min(n[u] - 1, (int)std::floor(std::max({p[0][0], p[1][0], p[2][0]})));
            const int j0 = std::max(0, (int)std::ceil(std::min({p[0][1], p[1][1], p[2][1]})));
            const int j1 = std::min(n[w] - 1, (int)std::floor(std::max({p[0][1], p[1][1], p[2][1]})));
            for (int j = j0; j <= j1; ++j)
                for (int i = i0; i <= i1; ++i) {
                    double bary[3];
                    bool in = true;
                    for (int q = 0; q < 3; ++q) {
                        const double* r = p[(q + 1) % 3];
                        const double* s = p[(q + 2) % 3];
                        bary[q] = ((r[0] - i) * (s[1] - j) - (s[0] - i) * (r[1] - j)) / area;
                        in = in && bary[q] >= 0;
                    }
                    if (in)
                        crossings[a][i + (size_t)n[u] * j].push_back(
                            (float)(bary[0] * p[0][2] + bary[1] * p[1][2] + bary[2] * p[2][2]));
                }
        }
    }
    // Parity along each axis, then a majority vote to survive small mesh flaws.
    for (int a = 0; a < 3; ++a) {
        const int u = (a + 1) % 3, w = (a + 2) % 3;
        for (int j = 0; j < n[w]; ++j)
            for (int i = 0; i < n[u]; ++i) {
                auto& hits = crossings[a][i + (size_t)n[u] * j];
                if (hits.empty()) continue;
                std::sort(hits.begin(), hits.end());
                size_t h = 0;
                for (int s = 0; s < n[a]; ++s) {
                    while (h < hits.size() && hits[h] < s) ++h;
                    votes[stride[a] * s + stride[u] * i + stride[w] * j] += h & 1;
                }
            }
    }
    size_t inside = 0;
    for (size_t i = 0; i < total; ++i)
        if (votes[i] >= 2) { c.phi[i] = -c.phi[i]; ++inside; }
    if (!inside) throw std::runtime_error("collider has no inside: the mesh must be closed and thicker than the SDF spacing");
    return c;
}

Pose Collider::pose(double time) const {
    if (motion.empty()) return {time, {0, 0, 0}, {0, 0, 0, 1}};
    if (time <= motion.front().time) return motion.front();
    if (time >= motion.back().time) return motion.back();
    const auto b = std::upper_bound(motion.begin(), motion.end(), time,
                                    [](double t, const Pose& p) { return t < p.time; });
    const auto a = b - 1;
    const float f = (float)((time - a->time) / (b->time - a->time));
    Pose r{time, a->T + (b->T - a->T) * f, {}};
    double cosine = 0;
    for (int i = 0; i < 4; ++i) cosine += (double)a->q[i] * b->q[i];
    const double sign = cosine < 0 ? -1 : 1;
    const double angle = std::acos(std::min(1.0, std::fabs(cosine)));
    const double s = std::sin(angle);
    const double wa = s < 1e-6 ? 1 - f : std::sin((1 - f) * angle) / s;
    const double wb = sign * (s < 1e-6 ? f : std::sin(f * angle) / s);
    double q[4], n = 0;
    for (int i = 0; i < 4; ++i) {
        q[i] = wa * a->q[i] + wb * b->q[i];
        n += q[i] * q[i];
    }
    for (int i = 0; i < 4; ++i) r.q[i] = (float)(q[i] / std::sqrt(n));
    return r;
}

ColliderView Collider::view(double time, double dt) const {
    const Pose a = pose(time), b = pose(time + dt);
    const float x = b.q[0], y = b.q[1], z = b.q[2], w = b.q[3];
    ColliderView c{};
    c.phi = phi.data();
    c.nx = nx; c.ny = ny; c.nz = nz;
    c.origin = origin;
    c.h = h; c.band = band; c.friction = friction;
    c.body = -1;
    c.R = {{{1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)},
            {2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)},
            {2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)}}};
    c.T = b.T;
    c.v = (b.T - a.T) * (float)(1 / dt);
    // Rotation vector of b * conj(a), taken the short way round.
    const Vec3 av = {a.q[0], a.q[1], a.q[2]}, bv = {x, y, z};
    Vec3 d = av * -w + bv * a.q[3] - cross(bv, av);
    if (dot(av, bv) + w * a.q[3] < 0) d = d * -1.0f;
    const float s = length(d);
    c.omega = s > 1e-9f ? d * (float)(2 * std::asin(std::min(1.0f, s)) / (s * dt)) : Vec3{0, 0, 0};
    return c;
}

std::vector<Pose> load_motion(const std::string& path) {
    std::ifstream in(path);
    if (!in) throw std::runtime_error("cannot open " + path);
    std::vector<Pose> keys;
    std::string line;
    while (std::getline(in, line)) {
        line = line.substr(0, line.find('#'));
        if (line.find_first_not_of(" \t\r") == std::string::npos) continue;
        std::istringstream s(line);
        Pose p{};
        if (!(s >> p.time >> p.T.x >> p.T.y >> p.T.z >> p.q[0] >> p.q[1] >> p.q[2] >> p.q[3]))
            throw std::runtime_error("bad key in " + path + ": " + line);
        const float n = std::sqrt(p.q[0] * p.q[0] + p.q[1] * p.q[1] + p.q[2] * p.q[2] + p.q[3] * p.q[3]);
        if (!(n > 0)) throw std::runtime_error("zero quaternion in " + path);
        for (float& q : p.q) q /= n;
        if (!keys.empty() && p.time <= keys.back().time)
            throw std::runtime_error("key times must increase in " + path);
        keys.push_back(p);
    }
    return keys;
}

}  // namespace mpm
