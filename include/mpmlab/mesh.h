#pragma once
#include <string>
#include <vector>

#include "mpmlab/collider.h"

namespace mpm {

struct Mesh {
    std::vector<Vec3> vertices;
    std::vector<int> indices;  // three per triangle
};
Mesh load_obj(const std::string& path);

struct Pose { double time; Vec3 T; float q[4]; };  // q = x, y, z, w

// A watertight mesh as an SDF plus its rigid motion. Before the first key and
// after the last one the pose is held.
struct Collider {
    std::vector<float> phi;
    int nx = 0, ny = 0, nz = 0;
    Vec3 origin{};
    float h = 0, band = 0, radius = 0;  // radius: farthest vertex from the local origin
    float friction = 0.6f;
    std::vector<Pose> motion;

    Pose pose(double time) const;
    // The view for a step from `time` to `time + dt`. phi points to host memory.
    ColliderView view(double time, double dt) const;
};

// `spacing` is the SDF sample distance; use the simulation dx or less.
Collider make_collider(const Mesh&, float spacing);
// Text, one key per line: time tx ty tz qx qy qz qw. '#' starts a comment.
std::vector<Pose> load_motion(const std::string& path);

}  // namespace mpm
