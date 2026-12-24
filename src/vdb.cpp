#include "mpmlab/solver.h"

#include <stdexcept>

#ifndef MPMLAB_OPENVDB
namespace mpm {
void save_vdb(const std::string&, const Params&, const Particles&) {
    throw std::runtime_error("this build has no OpenVDB support");
}
}  // namespace mpm
#else
#include <openvdb/openvdb.h>

namespace mpm {

void save_vdb(const std::string& path, const Params& p, const Particles& q) {
    openvdb::initialize();
    // Splat into the solver's own sparse blocks first; that is much faster than
    // going through a VDB accessor 27 times per particle.
    struct Cell { float amount[MAX_MATERIALS]; float mass; Vec3 momentum; };
    std::vector<int> table((size_t)table_size(p), -1);
    std::vector<long long> active;
    for (Vec3 x : q.x)
        for_blocks(p, make_stencil(p, x), [&](int, long long b) {
            if (table[(size_t)b] >= 0) return;
            table[(size_t)b] = (int)active.size();
            active.push_back(b);
        });
    std::vector<Cell> cells(active.size() * BLOCK_NODES, Cell{});
    const float fill = p.volume / (p.dx * p.dx * p.dx);
    bool used[MAX_MATERIALS] = {};
    for (size_t n = 0; n < q.size(); ++n) {
        const Stencil s = make_stencil(p, q.x[n]);
        const Locator at(p, s, table.data());
        const int m = q.material[n];
        used[m] = true;
        const float mass = p.volume * p.materials[m].density;
        for (int c = 0; c < 3; ++c)
            for (int b = 0; b < 3; ++b)
                for (int a = 0; a < 3; ++a) {
                    const float w = s.w[0][a] * s.w[1][b] * s.w[2][c];
                    // APIC velocity, so spin and shear inside a cell survive.
                    const Vec3 d = {(a - s.fx[0]) * p.dx, (b - s.fx[1]) * p.dx, (c - s.fx[2]) * p.dx};
                    Cell& g = cells[(size_t)at(a, b, c)];
                    g.amount[m] += w * fill;
                    g.mass += w * mass;
                    g.momentum = g.momentum + (q.v[n] + mul(q.C[n], d)) * (w * mass);
                }
    }

    // Integer index coordinates sit exactly on the solver nodes.
    const auto transform = openvdb::math::Transform::createLinearTransform(p.dx);
    auto scalar = [&](const std::string& name) {
        auto g = openvdb::FloatGrid::create(0.0f);
        g->setName(name);
        g->setTransform(transform->copy());
        g->setGridClass(openvdb::GRID_FOG_VOLUME);
        return g;
    };
    openvdb::GridPtrVec grids;
    const auto total = scalar("density");
    grids.push_back(total);
    openvdb::FloatGrid::Ptr part[MAX_MATERIALS];
    for (int m = 0; m < p.material_count; ++m)
        if (used[m]) {
            part[m] = scalar("density_" + std::to_string(m));
            grids.push_back(part[m]);
        }
    const auto velocity = openvdb::Vec3SGrid::create(openvdb::Vec3f(0, 0, 0));
    velocity->setName("v");
    velocity->setTransform(transform->copy());
    velocity->setVectorType(openvdb::VEC_CONTRAVARIANT_RELATIVE);
    grids.push_back(velocity);

    auto ta = total->getAccessor();
    auto va = velocity->getAccessor();
    const long long bx = block_count(p.nx), by = block_count(p.ny);
    for (size_t b = 0; b < active.size(); ++b) {
        const int i = (int)(active[b] % bx) * 4 - PAD, j = (int)(active[b] / bx % by) * 4 - PAD,
                  k = (int)(active[b] / (bx * by)) * 4 - PAD;
        for (int n = 0; n < BLOCK_NODES; ++n) {
            const Cell& g = cells[b * BLOCK_NODES + n];
            if (g.mass <= 0) continue;
            const openvdb::Coord c(i + (n & 3), j + ((n >> 2) & 3), k + (n >> 4));
            float sum = 0;
            for (float a : g.amount) sum += a;
            ta.setValue(c, sum);
            const float inv = 1 / g.mass;
            va.setValue(c, openvdb::Vec3f(g.momentum.x * inv, g.momentum.y * inv, g.momentum.z * inv));
        }
        for (int m = 0; m < p.material_count; ++m) {
            if (!part[m]) continue;
            auto pa = part[m]->getAccessor();
            for (int n = 0; n < BLOCK_NODES; ++n) {
                const float a = cells[b * BLOCK_NODES + n].amount[m];
                if (a > 0) pa.setValue({i + (n & 3), j + ((n >> 2) & 3), k + (n >> 4)}, a);
            }
        }
    }
    openvdb::io::File file(path);
    file.write(grids);
    file.close();
}

}  // namespace mpm
#endif
