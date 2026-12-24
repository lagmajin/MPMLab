// Rigid colliders stored as a signed distance grid in the mesh's own frame.
#pragma once
#include "mpmlab/math.h"

namespace mpm {

constexpr int MAX_COLLIDERS = 4;

struct ColliderView {
    const float* phi;  // m, negative inside, clamped to +-band
    int nx, ny, nz;
    Vec3 origin;       // local position of sample (0, 0, 0)
    float h, band;
    Mat3 R;            // local to world at the end of the step
    Vec3 T;
    Vec3 v, omega;     // rigid motion over the step, omega about T
    float friction;
    int body;          // >= 0 if the material pushes it back
};

struct ColliderSet { int count; ColliderView item[MAX_COLLIDERS]; };

MPM_HD Vec3 cross(Vec3 a, Vec3 b) {
    return {a.y * b.z - a.z * b.y, a.z * b.x - a.x * b.z, a.x * b.y - a.y * b.x};
}
MPM_HD Vec3 mul_t(const Mat3& a, Vec3 v) {
    return {a.m[0][0] * v.x + a.m[1][0] * v.y + a.m[2][0] * v.z,
            a.m[0][1] * v.x + a.m[1][1] * v.y + a.m[2][1] * v.z,
            a.m[0][2] * v.x + a.m[1][2] * v.y + a.m[2][2] * v.z};
}

// Per collider slot: 21 of sum m J J^T (upper), 6 of sum m J (n.v) and 6 of
// impulse and angular impulse delivered.
constexpr int BODY_SUMS = 33;

// Distance at world point x. The unit world normal is zero where the field is
// flat, which happens deeper inside than `band`.
MPM_HD float sample(const ColliderView& c, Vec3 x, Vec3& normal) {
    normal = {0, 0, 0};
    const Vec3 l = (mul_t(c.R, x - c.T) - c.origin) * (1.0f / c.h);
    if (!(l.x >= 0 && l.y >= 0 && l.z >= 0 && l.x < c.nx - 1 && l.y < c.ny - 1 && l.z < c.nz - 1))
        return c.band;
    const int i = (int)l.x, j = (int)l.y, k = (int)l.z;
    const float a = l.x - i, b = l.y - j, d = l.z - k;
    const long long row = c.nx, layer = (long long)c.nx * c.ny, o = i + row * j + layer * k;
    const float* f = c.phi + o;
    const float f00 = f[0] + a * (f[1] - f[0]);
    const float f10 = f[row] + a * (f[row + 1] - f[row]);
    const float f01 = f[layer] + a * (f[layer + 1] - f[layer]);
    const float f11 = f[layer + row] + a * (f[layer + row + 1] - f[layer + row]);
    const float g0 = f00 + b * (f10 - f00), g1 = f01 + b * (f11 - f01);
    const float dx0 = (f[1] - f[0]) * (1 - b) + (f[row + 1] - f[row]) * b;
    const float dx1 = (f[layer + 1] - f[layer]) * (1 - b) + (f[layer + row + 1] - f[layer + row]) * b;
    const Vec3 g = {dx0 + d * (dx1 - dx0), (f10 - f00) * (1 - d) + (f11 - f01) * d, g1 - g0};
    const float n = length(g);
    if (n > 1e-3f * c.h) normal = mul(c.R, g * (1.0f / n));
    return g0 + d * (g1 - g0);
}

MPM_HD Vec3 velocity_at(const ColliderView& c, Vec3 x) { return c.v + cross(c.omega, x - c.T); }

}  // namespace mpm
