#include "mpmlab/body.h"

#include <algorithm>
#include <cmath>
#include <stdexcept>

namespace mpm {
namespace {

Mat3 transpose(const Mat3& a) {
    Mat3 r;
    for (int i = 0; i < 3; ++i)
        for (int j = 0; j < 3; ++j) r.m[i][j] = a.m[j][i];
    return r;
}
Mat3 to_world(const Mat3& R, const Mat3& local) { return mul(mul(R, local), transpose(R)); }

Mat3 inverse(const Mat3& a) {
    const auto& m = a.m;
    Mat3 r;
    for (int i = 0; i < 3; ++i)
        for (int j = 0; j < 3; ++j) {  // cyclic cofactors carry their own sign
            const int i1 = (i + 1) % 3, i2 = (i + 2) % 3, j1 = (j + 1) % 3, j2 = (j + 2) % 3;
            r.m[j][i] = m[i1][j1] * m[i2][j2] - m[i1][j2] * m[i2][j1];
        }
    const float det = m[0][0] * r.m[0][0] + m[0][1] * r.m[1][0] + m[0][2] * r.m[2][0];
    for (auto& row : r.m)
        for (float& e : row) e /= det;
    return r;
}

// Gauss elimination with pivoting; the matrix is symmetric positive definite.
void solve6(double A[6][6], double b[6]) {
    for (int c = 0; c < 6; ++c) {
        for (int r = c + 1; r < 6; ++r) {
            const double f = A[r][c] / A[c][c];
            for (int k = c; k < 6; ++k) A[r][k] -= f * A[c][k];
            b[r] -= f * b[c];
        }
    }
    for (int r = 5; r >= 0; --r) {
        for (int k = r + 1; k < 6; ++k) b[r] -= A[r][k] * b[k];
        b[r] /= A[r][r];
    }
}

}  // namespace

Mat3 RigidBody::rotation() const {
    const float x_ = q[0], y = q[1], z = q[2], w = q[3];
    return {{{1 - 2 * (y * y + z * z), 2 * (x_ * y - z * w), 2 * (x_ * z + y * w)},
             {2 * (x_ * y + z * w), 1 - 2 * (x_ * x_ + z * z), 2 * (y * z - x_ * w)},
             {2 * (x_ * z - y * w), 2 * (y * z + x_ * w), 1 - 2 * (x_ * x_ + y * y)}}};
}
Vec3 RigidBody::omega() const { return mul(to_world(rotation(), inertia_inv), L); }
void RigidBody::spin(Vec3 w) { L = mul(to_world(rotation(), inertia), w); }

RigidBody make_body(Mesh mesh, float spacing, float density, float friction) {
    if (!(density > 0)) throw std::invalid_argument("body density must be positive");
    // Exact integrals over the tetrahedra between the origin and each face.
    double V = 0, c[3] = {0, 0, 0}, C[3][3] = {};
    for (size_t t = 0; t + 2 < mesh.indices.size(); t += 3) {
        double p[3][3];
        for (int k = 0; k < 3; ++k) {
            const Vec3 v = mesh.vertices.at((size_t)mesh.indices[t + k]);
            p[k][0] = v.x; p[k][1] = v.y; p[k][2] = v.z;
        }
        const double det = p[0][0] * (p[1][1] * p[2][2] - p[1][2] * p[2][1]) -
                           p[0][1] * (p[1][0] * p[2][2] - p[1][2] * p[2][0]) +
                           p[0][2] * (p[1][0] * p[2][1] - p[1][1] * p[2][0]);
        double s[3];
        for (int i = 0; i < 3; ++i) s[i] = p[0][i] + p[1][i] + p[2][i];
        V += det / 6;
        for (int i = 0; i < 3; ++i) {
            c[i] += det * s[i] / 24;
            for (int j = 0; j < 3; ++j)
                C[i][j] += det * (p[0][i] * p[0][j] + p[1][i] * p[1][j] + p[2][i] * p[2][j] + s[i] * s[j]) / 120;
        }
    }
    if (V == 0) throw std::runtime_error("body mesh has no volume");
    for (double& a : c) a /= V;
    for (int i = 0; i < 3; ++i)
        for (int j = 0; j < 3; ++j) C[i][j] -= V * c[i] * c[j];
    const double sign = V < 0 ? -1 : 1;  // faces wound inward
    V *= sign;

    RigidBody b;
    const double trace = sign * (C[0][0] + C[1][1] + C[2][2]);
    for (int i = 0; i < 3; ++i)
        for (int j = 0; j < 3; ++j)
            b.inertia.m[i][j] = (float)(density * ((i == j ? trace : 0) - sign * C[i][j]));
    b.inertia_inv = inverse(b.inertia);
    b.mass = (float)(density * V);
    b.x = {(float)c[0], (float)c[1], (float)c[2]};
    for (Vec3& v : mesh.vertices) v = v - b.x;
    b.shape = make_collider(mesh, spacing);
    b.shape.friction = friction;
    const size_t stride = std::max<size_t>(1, mesh.vertices.size() / 3000);
    for (size_t i = 0; i < mesh.vertices.size(); i += stride) b.points.push_back(mesh.vertices[i]);
    return b;
}

ColliderView body_view(const RigidBody& b, Vec3 gravity, float dt) {
    ColliderView c = b.shape.view(0, dt);  // a shape has no motion of its own
    c.R = b.rotation();
    c.T = b.x;
    c.v = b.v + gravity * dt;
    c.omega = b.omega();
    return c;
}

void predict_body(const RigidBody& b, const double* sums, ColliderView& view) {
    const Mat3 I = to_world(view.R, b.inertia);
    const double U[6] = {view.v.x, view.v.y, view.v.z, view.omega.x, view.omega.y, view.omega.z};
    double M[6][6] = {}, A[6][6], rhs[6];
    for (int i = 0; i < 3; ++i) M[i][i] = b.mass;
    for (int i = 0; i < 3; ++i)
        for (int j = 0; j < 3; ++j) M[3 + i][3 + j] = I.m[i][j];
    int k = 0;
    for (int i = 0; i < 6; ++i)
        for (int j = i; j < 6; ++j, ++k) {
            A[i][j] = M[i][j] + sums[k];
            A[j][i] = M[j][i] + sums[k];
        }
    for (int i = 0; i < 6; ++i) {
        rhs[i] = sums[21 + i];
        for (int j = 0; j < 6; ++j) rhs[i] += M[i][j] * U[j];
    }
    solve6(A, rhs);
    view.v = {(float)rhs[0], (float)rhs[1], (float)rhs[2]};
    view.omega = {(float)rhs[3], (float)rhs[4], (float)rhs[5]};
}

void finish_body(RigidBody& b, const double* sums, const Params& p, float dt) {
    b.v = b.v + p.gravity * dt + Vec3{(float)sums[27], (float)sums[28], (float)sums[29]} * (1 / b.mass);
    b.L = b.L + Vec3{(float)sums[30], (float)sums[31], (float)sums[32]};

    const Mat3 R = b.rotation();
    const Mat3 inv = to_world(R, b.inertia_inv);
    if (p.walls) {
        // Sequential impulses at the surface points outside the box, then a
        // shift that removes the deepest penetration on each side.
        const float size[3] = {p.size.x, p.size.y, p.size.z};
        float low[3] = {0, 0, 0}, high[3] = {0, 0, 0};
        for (int sweep = 0; sweep < 6; ++sweep)
            for (Vec3 local : b.points) {
                const Vec3 r = mul(R, local), x = b.x + r;
                const float at[3] = {x.x, x.y, x.z};
                for (int a = 0; a < 3; ++a)
                    for (int side = 0; side < 2; ++side) {
                        const float depth = side ? at[a] - size[a] : -at[a];
                        if (depth <= 0) continue;
                        float& push = side ? high[a] : low[a];
                        push = std::max(push, depth);
                        const float s = side ? -1.0f : 1.0f;
                        const Vec3 n = {a == 0 ? s : 0, a == 1 ? s : 0, a == 2 ? s : 0};
                        const Vec3 u = b.v + cross(mul(inv, b.L), r);
                        const float vn = dot(u, n);
                        if (vn >= 0) continue;
                        auto mobility = [&](Vec3 d) {
                            return 1 / b.mass + dot(cross(mul(inv, cross(r, d)), r), d);
                        };
                        const float bounce = vn < -0.5f ? b.restitution : 0.0f;
                        const float jn = -(1 + bounce) * vn / mobility(n);
                        Vec3 J = n * jn;
                        const Vec3 t = u - n * vn;
                        const float slide = length(t);
                        if (slide > 1e-6f) {
                            const Vec3 d = t * (1 / slide);
                            J = J - d * std::min(p.wall_friction * jn, slide / mobility(d));
                        }
                        b.v = b.v + J * (1 / b.mass);
                        b.L = b.L + cross(r, J);
                    }
            }
        b.x = b.x + Vec3{low[0] - high[0], low[1] - high[1], low[2] - high[2]};
    }

    b.x = b.x + b.v * dt;
    const Vec3 w = mul(inv, b.L);
    const float rate = length(w);
    if (rate > 1e-9f) {
        const float s = std::sin(rate * dt / 2) / rate, cw = std::cos(rate * dt / 2);
        const float dx = w.x * s, dy = w.y * s, dz = w.z * s;
        const float* a = b.q;
        const float next[4] = {cw * a[0] + dx * a[3] + dy * a[2] - dz * a[1],
                               cw * a[1] + dy * a[3] + dz * a[0] - dx * a[2],
                               cw * a[2] + dz * a[3] + dx * a[1] - dy * a[0],
                               cw * a[3] - dx * a[0] - dy * a[1] - dz * a[2]};
        const float n = std::sqrt(next[0] * next[0] + next[1] * next[1] + next[2] * next[2] + next[3] * next[3]);
        for (int i = 0; i < 4; ++i) b.q[i] = next[i] / n;
    }
}

}  // namespace mpm
