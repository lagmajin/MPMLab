// Small float math shared by the CPU and CUDA backends.
#pragma once
#include <math.h>

#ifdef __CUDACC__
#define MPM_HD __host__ __device__ inline
#else
#define MPM_HD inline
#endif

namespace mpm {

struct Vec3 { float x, y, z; };

MPM_HD Vec3 operator+(Vec3 a, Vec3 b) { return {a.x + b.x, a.y + b.y, a.z + b.z}; }
MPM_HD Vec3 operator-(Vec3 a, Vec3 b) { return {a.x - b.x, a.y - b.y, a.z - b.z}; }
MPM_HD Vec3 operator*(Vec3 a, float s) { return {a.x * s, a.y * s, a.z * s}; }
MPM_HD float dot(Vec3 a, Vec3 b) { return a.x * b.x + a.y * b.y + a.z * b.z; }
MPM_HD float length(Vec3 a) { return sqrtf(dot(a, a)); }

// Row-major 3x3 matrix.
struct Mat3 { float m[3][3]; };

MPM_HD Mat3 zero3() { return {{{0, 0, 0}, {0, 0, 0}, {0, 0, 0}}}; }
MPM_HD Mat3 identity3() { return {{{1, 0, 0}, {0, 1, 0}, {0, 0, 1}}}; }
MPM_HD Mat3 mul(const Mat3& a, const Mat3& b) {
    Mat3 r;
    for (int i = 0; i < 3; ++i)
        for (int j = 0; j < 3; ++j)
            r.m[i][j] = a.m[i][0] * b.m[0][j] + a.m[i][1] * b.m[1][j] + a.m[i][2] * b.m[2][j];
    return r;
}
MPM_HD Vec3 mul(const Mat3& a, Vec3 v) {
    return {a.m[0][0] * v.x + a.m[0][1] * v.y + a.m[0][2] * v.z,
            a.m[1][0] * v.x + a.m[1][1] * v.y + a.m[1][2] * v.z,
            a.m[2][0] * v.x + a.m[2][1] * v.y + a.m[2][2] * v.z};
}
// a * diag(d) * b^T
MPM_HD Mat3 mul_diag_t(const Mat3& a, const float d[3], const Mat3& b) {
    Mat3 r;
    for (int i = 0; i < 3; ++i)
        for (int j = 0; j < 3; ++j)
            r.m[i][j] = a.m[i][0] * d[0] * b.m[j][0] + a.m[i][1] * d[1] * b.m[j][1] +
                        a.m[i][2] * d[2] * b.m[j][2];
    return r;
}

// F = U diag(s) V^T by one-sided Jacobi. s is positive and unsorted. Columns
// of U are the normalized columns of F V, so F must be non-singular; an
// elastic deformation gradient with bounded strain always is.
MPM_HD void svd3(const Mat3& F, Mat3& U, float s[3], Mat3& V) {
    U = F;
    V = identity3();
    for (int sweep = 0; sweep < 6; ++sweep) {
        for (int pair = 0; pair < 3; ++pair) {
            const int p = pair == 2 ? 1 : 0;
            const int q = pair == 0 ? 1 : 2;
            float a = 0, b = 0, c = 0;
            for (int i = 0; i < 3; ++i) {
                a += U.m[i][p] * U.m[i][p];
                b += U.m[i][q] * U.m[i][q];
                c += U.m[i][p] * U.m[i][q];
            }
            if (fabsf(c) <= 1e-9f * sqrtf(a * b)) continue;
            const float z = (b - a) / (2.0f * c);
            const float t = (z >= 0 ? 1.0f : -1.0f) / (fabsf(z) + sqrtf(1.0f + z * z));
            const float cs = 1.0f / sqrtf(1.0f + t * t), sn = cs * t;
            for (int i = 0; i < 3; ++i) {
                const float up = U.m[i][p], uq = U.m[i][q];
                U.m[i][p] = cs * up - sn * uq;
                U.m[i][q] = sn * up + cs * uq;
                const float vp = V.m[i][p], vq = V.m[i][q];
                V.m[i][p] = cs * vp - sn * vq;
                V.m[i][q] = sn * vp + cs * vq;
            }
        }
    }
    for (int j = 0; j < 3; ++j) {
        s[j] = sqrtf(U.m[0][j] * U.m[0][j] + U.m[1][j] * U.m[1][j] + U.m[2][j] * U.m[2][j]);
        const float inv = 1.0f / fmaxf(s[j], 1e-12f);
        for (int i = 0; i < 3; ++i) U.m[i][j] *= inv;
    }
}

}  // namespace mpm
