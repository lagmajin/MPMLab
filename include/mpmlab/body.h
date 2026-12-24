// Rigid bodies that the material pushes back. See docs/theory/04-rigid-coupling.md.
#pragma once
#include <vector>

#include "mpmlab/kernels.h"
#include "mpmlab/mesh.h"

namespace mpm {

struct RigidBody {
    Collider shape;            // SDF in the body frame, origin at the center of mass
    std::vector<Vec3> points;  // surface, body frame, for the box walls
    float mass = 0;            // kg
    Mat3 inertia{}, inertia_inv{};  // body frame
    Vec3 x{}, v{};             // center of mass, velocity
    Vec3 L{};                  // angular momentum about x, world frame
    float q[4] = {0, 0, 0, 1};
    float restitution = 0.2f;  // against the box walls

    Mat3 rotation() const;
    Vec3 omega() const;
    void spin(Vec3 omega);     // sets L
};

// A watertight mesh of uniform `density`. The mesh is moved so that its center
// of mass is the origin; `x` starts at where that center was.
RigidBody make_body(Mesh mesh, float spacing, float density, float friction = 0.5f);

// The view a step of `dt` starts from: current pose, gravity already added.
ColliderView body_view(const RigidBody&, Vec3 gravity, float dt);
// Solves for the velocity at the end of the step, counting the mass of the
// material in contact, and writes it to the view. `sums` holds BODY_SUMS values.
void predict_body(const RigidBody&, const double* sums, ColliderView&);
// Applies the impulses the grid delivered, then the box walls, then moves.
void finish_body(RigidBody&, const double* sums, const Params&, float dt);

}  // namespace mpm
