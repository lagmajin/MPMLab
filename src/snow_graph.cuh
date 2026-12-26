// A graph owns only its executable. Captured buffers belong to the solver.
// Replay on the same default stream as sort, uploads and result copies.
struct StepGraph {
    cudaGraphExec_t exec = nullptr;
    ~StepGraph() { clear(); }
    void clear() {
        if (exec)
            cudaGraphExecDestroy(exec);
        exec = nullptr;
    }
    template <class Fn> void run(int steps, Fn submit) {
        if (!exec) {
            cudaStream_t stream;
            check(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking), "graph stream");
            cudaGraph_t graph = nullptr;
            auto status = cudaStreamBeginCapture(stream, cudaStreamCaptureModeThreadLocal);
            if (status == cudaSuccess) {
                for (int j = 0; j < steps; ++j)
                    submit(stream);
                status = cudaStreamEndCapture(stream, &graph);
            }
            cudaStreamDestroy(stream);
            check(status, "capture snow steps");
            status = cudaGraphInstantiate(&exec, graph, nullptr, nullptr, 0);
            cudaGraphDestroy(graph);
            check(status, "instantiate snow steps");
        }
        check(cudaGraphLaunch(exec, nullptr), "launch snow steps");
    }
};

// Bin by physical block coordinate directly, independent of the current active slots.
__global__ void spatial_bins(Params p, const Vec3 *x, int n, int *bins, int *order) {
    int i = int(thread_id());
    if (i >= n)
        return;
    auto s = make_stencil(p, x[i]);
    int key = int(block_index(p, s.i >> 2, s.j >> 2, s.k >> 2));
    int slot = atomicAdd(bins + key, 1);
    if (order)
        order[slot] = i;
}
__global__ void offsets(int *bins, int count) {
    // 4096 entries max. Scan contiguous runs of 16 per thread, then scan their sums.
    __shared__ int sums[GROUP];
    int t = threadIdx.x, base = t * 16, local = 0;
    for (int i = base; i < base + 16 && i < count; ++i) {
        int value = bins[i];
        bins[i] = local;
        local += value;
    }
    sums[t] = local;
    __syncthreads();
    for (int d = 1; d < GROUP; d *= 2) {
        int a = t >= d ? sums[t - d] : 0;
        __syncthreads();
        sums[t] += a;
        __syncthreads();
    }
    for (int i = base; i < base + 16 && i < count; ++i)
        bins[i] += sums[t] - local;
}
