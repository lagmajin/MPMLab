// Included inside solver.cu. Blocks are packed in [0,count). Grid contents
// are transient, so swapping the last slot into a hole needs no node copy.
struct Batch {
    double t, end;
    int steps, speed, blocks;
    float dt;
    ColliderSet set;
};
struct Track {
    Pose pose[16];
    int count;
    __device__ Vec3 at(double t) const {
        if (t <= pose[0].time)
            return pose[0].T;
        for (int j = 1; j < count; ++j)
            if (t < pose[j].time) {
                const auto &a = pose[j - 1], &b = pose[j];
                return a.T + (b.T - a.T) * float((t - a.time) / (b.time - a.time));
            }
        return pose[count - 1].T;
    }
};
__global__ void tick(Batch *b, float dx, Track track) {
    b->dt = 0;
    double left = b->end - b->t;
    if (left <= 1e-9)
        return;
    float speed = __int_as_float(b->speed);
    if (!isfinite(speed) || speed <= 0) {
        b->steps = -1;
        b->t = b->end;
        return;
    }
    b->speed = 0;
    speed = fmaxf(speed, 1e-3f);
    Vec3 start = {};
    if (track.count) {
        start = track.at(b->t);
        double probe = fmin(left, .4 * dx / speed);
        speed += length((track.at(b->t + probe) - start) * float(1 / probe));
    }
    double dt = left / ceil(left / (.4 * dx / speed));
    b->dt = float(dt);
    if (track.count) {
        auto &c = b->set.item[0];
        c.T = track.at(b->t + b->dt);
        c.v = (c.T - start) * float(1. / b->dt);
    }
    b->t += dt;
    ++b->steps;
}
struct Changes {
    Solver::ScheduleStats *stats;
    int3 *previous;
    int *refs, *marked, *list, *size;
    __device__ void update(const Params &p, int3 key, int sign) const {
        for (int z = key.z / 2; z <= (key.z + 1) / 2; ++z)
            for (int y = key.y / 2; y <= (key.y + 1) / 2; ++y)
                for (int x = key.x / 2; x <= (key.x + 1) / 2; ++x) {
                    int block = int(block_index(p, x, y, z));
                    int old = atomicAdd(refs + block, sign);
                    if (old == (sign < 0 ? 1 : 0) && !atomicExch(marked + block, 1))
                        list[atomicAdd(size, 1)] = block;
                }
    }
};
__global__ void changed(Params p, ParticleView q, int n, Changes c, const Batch *batch) {
    int i = int(thread_id());
    if (i >= n || (batch && !batch->dt))
        return;
    auto s = make_stencil(p, q.x[i]);
    // A 3-node support starting at 4a or 4a+1 uses only block a;
    // starts 4a+2 and 4a+3 also use a+1.
    int3 key = make_int3(s.i / 2, s.j / 2, s.k / 2);
    int3 &old = c.previous[q.id[i]];
    if (key.x == old.x && key.y == old.y && key.z == old.z)
        return;
    if (old.x >= 0)
        c.update(p, old, -1);
    c.update(p, key, 1);
    old = key;
}
__global__ void reconcile(Changes c, int *table, long long *active, int *count, const Batch *batch) {
    if (batch && !batch->dt)
        return;
    int n = *count;
    for (int j = 0; j < *c.size; ++j) {
        int b = c.list[j], slot = table[b];
        c.marked[b] = 0;
        if (c.refs[b] && slot < 0) {
            ++c.stats->inserted;
            active[n] = b;
            table[b] = n++;
        } else if (!c.refs[b] && slot >= 0) {
            ++c.stats->removed;
            auto last = active[--n];
            active[slot] = last;
            table[last] = slot;
            table[b] = -1;
        }
    }
    c.stats->active_sum += n;
    *count = n;
    *c.size = 0;
}
__global__ void reset_slots(Batch *b, int *table, const long long *active) {
    if (!b->dt)
        return;
    for (int j = threadIdx.x; j < b->blocks; j += blockDim.x)
        table[active[j]] = -1;
    __syncthreads();
    if (!threadIdx.x)
        b->blocks = 0;
}
__global__ void rebuild(Params p, const Vec3 *x, int n, Batch *b, Activate a) {
    int i = int(thread_id());
    if (b->dt && i < n)
        touch(p, x[i], a);
}
__global__ void clear_nodes(Node *grid, const Batch *b) {
    auto i = thread_id();
    if (b->dt && i < b->blocks * BLOCK_NODES)
        grid[i] = {};
}
__global__ void scatter_batch(Params p, ParticleView q, int n, const Batch *b, const int *table, Node *grid) {
    auto i = thread_id();
    if (b->dt && i < n)
        p2g(p, q, i, b->dt, table, AtomicAdd{grid});
}
__global__ void nodes_batch(Params p, Node *grid, const long long *active, const Batch *b) {
    auto n = thread_id();
    if (!b->dt || n >= b->blocks * BLOCK_NODES)
        return;
    int i, j, k;
    sparse_coords(p, active[n / BLOCK_NODES], int(n % BLOCK_NODES), i, j, k);
    grid_node(p, grid[n], i, j, k, b->dt, b->set, AtomicSum{nullptr});
}
__global__ void gather_batch(Params p, ParticleView q, int n, const Batch *b, const int *table,
                             const Node *grid) {
    auto i = thread_id();
    if (b->dt && i < n)
        g2p(p, q, i, b->dt, grid, table, b->set);
}
