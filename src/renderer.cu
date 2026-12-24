// CUDA path tracer. It runs the same kernels as the CPU renderer.
#include <utility>

#include "cuda_buffer.h"
#include "mpmlab/renderer.h"

namespace mpm {
namespace {

struct AddCell {
    Cell* cells;
    __device__ void operator()(long long k, Cell a) const {
        atomicAdd(&cells[k].density, a.density);
        atomicAdd(&cells[k].rest.x, a.rest.x);
        atomicAdd(&cells[k].rest.y, a.rest.y);
        atomicAdd(&cells[k].rest.z, a.rest.z);
        atomicAdd(&cells[k].damp, a.damp);
    }
};

struct AddFloat {
    float* cells;
    __device__ void operator()(long long k, float a) const { atomicAdd(&cells[k], a); }
};

__global__ void splat_kernel(RenderParams p, const Vec3* x, const Vec3* rest, const float* damp, long long n,
                             Cell* cells) {
    const long long i = thread_id();
    if (i < n) splat(p, x[i], rest[i], damp ? damp[i] : 0.0f, AddCell{cells});
}

__global__ void haze_kernel(RenderParams p, const HazePoint* points, long long n, float* haze) {
    const long long i = thread_id();
    if (i < n) splat_haze(p, points[i], AddFloat{haze});
}

__global__ void water_kernel(RenderParams p, const Vec3* x, long long n, float* water) {
    const long long i = thread_id();
    if (i < n) splat_haze(p, HazePoint{x[i], p.water_radius, p.water_volume}, AddFloat{water});
}

template <class T>
__global__ void brick_kernel(RenderParams p, const T* cells, long long n, float* bricks) {
    const long long i = thread_id();
    if (i < n) bricks[i] = brick_max(p, cells, i);
}

__global__ void trace_kernel(RenderParams p, Scene scene, int first, int count, Pixel* image) {
    const long long i = thread_id();
    if (i < (long long)p.width * p.height)
        sample_pixel(p, scene, (int)(i % p.width), (int)(i / p.width), first, count, image[i]);
}

__global__ void resolve_kernel(Pixel* image, long long n, int samples, Filtered* out) {
    const long long i = thread_id();
    if (i < n) out[i] = resolve(image[i], samples);
}

__global__ void atrous_kernel(RenderParams p, const Pixel* guide, const Filtered* in, int stride, Filtered* out) {
    const long long i = thread_id();
    if (i < (long long)p.width * p.height)
        out[i] = atrous(p, guide, in, (int)(i % p.width), (int)(i / p.width), stride);
}

__global__ void combine_kernel(const Pixel* guide, const Filtered* in, long long n, Vec3* out) {
    const long long i = thread_id();
    if (i < n) out[i] = mulv(in[i].light, demodulator(guide[i].albedo));
}

class CudaRenderer final : public Renderer {
public:
    std::vector<Vec3> render(const Params& params, const std::vector<Vec3>& x,
                             const std::vector<Vec3>& rest, const View& view) override {
        const RenderParams p = make_render_params(params, view);
        const long long n = (long long)x.size(), pixels = (long long)p.width * p.height;
        x_.put(x);
        rest_.put(rest);
        if (!view.damp.empty()) damp_.put(view.damp);
        cells_.resize((size_t)p.nx * p.ny * p.nz);
        cells_.fill_bytes(0);
        bricks_.resize((size_t)p.bx * p.by * p.bz);
        pixels_.resize((size_t)pixels);
        pixels_.fill_bytes(0);
        light_.resize((size_t)pixels);
        next_.resize((size_t)pixels);
        image_.resize((size_t)pixels);
        if (n) splat_kernel<<<groups(n), GROUP>>>(p, x_.data, rest_.data, view.damp.empty() ? nullptr : damp_.data, n, cells_.data);
        const long long bricks = (long long)bricks_.count;
        brick_kernel<Cell><<<groups(bricks), GROUP>>>(p, cells_.data, bricks, bricks_.data);
        check(cudaGetLastError(), "splat");
        Scene scene{cells_.data, bricks_.data, nullptr, nullptr, nullptr, nullptr};
        if (!view.haze.empty()) {
            const long long specks = (long long)view.haze.size();
            points_.put(view.haze);
            haze_.resize(cells_.count);
            haze_.fill_bytes(0);
            haze_bricks_.resize(bricks_.count);
            haze_kernel<<<groups(specks), GROUP>>>(p, points_.data, specks, haze_.data);
            brick_kernel<float><<<groups(bricks), GROUP>>>(p, haze_.data, bricks, haze_bricks_.data);
            check(cudaGetLastError(), "dust");
            scene.haze = haze_.data;
            scene.haze_bricks = haze_bricks_.data;
        }
        if (!view.water.empty()) {
            const long long drops = (long long)view.water.size();
            drops_.put(view.water);
            water_.resize(cells_.count);
            water_.fill_bytes(0);
            water_bricks_.resize(bricks_.count);
            water_kernel<<<groups(drops), GROUP>>>(p, drops_.data, drops, water_.data);
            brick_kernel<float><<<groups(bricks), GROUP>>>(p, water_.data, bricks, water_bricks_.data);
            check(cudaGetLastError(), "water");
            scene.water = water_.data;
            scene.water_bricks = water_bricks_.data;
        }
        // Short launches keep Windows from resetting a busy display GPU.
        for (int s = 0; s < view.samples; s += PASS) {
            const int count = view.samples - s < PASS ? view.samples - s : PASS;
            trace_kernel<<<groups(pixels), GROUP>>>(p, scene, s, count, pixels_.data);
            check(cudaDeviceSynchronize(), "trace");
        }
        resolve_kernel<<<groups(pixels), GROUP>>>(pixels_.data, pixels, view.samples, light_.data);
        Filtered* from = light_.data;
        Filtered* to = next_.data;
        for (int level = 0; view.denoise && level < DENOISE_LEVELS; ++level) {
            atrous_kernel<<<groups(pixels), GROUP>>>(p, pixels_.data, from, 1 << level, to);
            std::swap(from, to);
        }
        combine_kernel<<<groups(pixels), GROUP>>>(pixels_.data, from, pixels, image_.data);
        check(cudaGetLastError(), "denoise");
        std::vector<Vec3> image;
        image_.get(image);
        return image;
    }

private:
    static constexpr int PASS = 4;
    Buffer<Vec3> x_, rest_, image_, drops_;
    Buffer<Cell> cells_;
    Buffer<float> bricks_, haze_, haze_bricks_, water_, water_bricks_, damp_;
    Buffer<HazePoint> points_;
    Buffer<Pixel> pixels_;
    Buffer<Filtered> light_, next_;
};

}  // namespace

std::unique_ptr<Renderer> make_cuda_renderer() { return std::unique_ptr<Renderer>(new CudaRenderer()); }

}  // namespace mpm
