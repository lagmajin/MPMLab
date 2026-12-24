// Writes a small mixed scene and reads it back through OpenVDB.
#include <openvdb/openvdb.h>

#include <cmath>
#include <cstdio>

#include "mpmlab/solver.h"

using namespace mpm;

int main() {
    const Params p = make_params({0.8f, 0.4f, 0.4f}, 0.02f, std::vector<Material>{make_sand(), make_water()});
    Particles q;
    fill_box(q, p, {0.1f, 0.1f, 0.1f}, {0.2f, 0.2f, 0.2f}, 1, 0);
    fill_box(q, p, {0.5f, 0.1f, 0.1f}, {0.2f, 0.1f, 0.2f}, 2, 1);
    for (size_t i = 0; i < q.size(); ++i) q.v[i] = {1, 2, q.material[i] ? -3.0f : 3.0f};
    save_vdb("test_out.vdb", p, q);

    openvdb::initialize();
    openvdb::io::File file("test_out.vdb");
    file.open();
    auto scalar = [&](const char* n) { return openvdb::gridPtrCast<openvdb::FloatGrid>(file.readGrid(n)); };
    const auto density = scalar("density"), sand = scalar("density_0"), water = scalar("density_1");
    const auto v = openvdb::gridPtrCast<openvdb::Vec3SGrid>(file.readGrid("v"));
    file.close();
    std::remove("test_out.vdb");
    auto volume = [&](const openvdb::FloatGrid::Ptr& g) {
        double sum = 0;
        for (auto i = g->cbeginValueOn(); i; ++i) sum += *i;
        return sum * std::pow(g->voxelSize()[0], 3);
    };
    auto near = [](double a, double b, double tolerance) { return std::fabs(a - b) < tolerance; };
    const auto c = density->worldToIndex(openvdb::Vec3d(0.2, 0.2, 0.2));
    const auto u = v->getConstAccessor().getValue(openvdb::Coord::round(v->worldToIndex(openvdb::Vec3d(0.6, 0.14, 0.2))));
    const bool ok = near(volume(density), 0.012, 1e-5) && near(volume(sand), 0.008, 1e-5) &&
                    near(volume(water), 0.004, 1e-5) &&
                    near(density->getConstAccessor().getValue(openvdb::Coord::round(c)), 1, 0.1) &&
                    near(u[0], 1, 1e-3) && near(u[1], 2, 1e-3) && near(u[2], -3, 1e-3);
    std::printf("%s  VDB volumes %g %g %g m^3, water velocity %g %g %g\n", ok ? "ok  " : "FAIL",
                volume(density), volume(sand), volume(water), u[0], u[1], u[2]);
    return ok ? 0 : 1;
}
