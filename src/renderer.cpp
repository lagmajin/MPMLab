#include "mpmlab/renderer.h"

#include <algorithm>
#include <cmath>
#include <stdexcept>
#include <thread>
#include <utility>

namespace mpm {

RenderParams make_render_params(const Params& p, const View& v) {
    RenderParams r{};
    r.h = 0.5f * p.dx;
    r.radius = v.look.radius * p.dx;
    // Room for a full splat outside the box, so surfaces at the walls close.
    const float pad = r.radius + 2 * r.h;
    r.origin = Vec3{-pad, -pad, -pad};
    r.floor_row = (pad + 0.5f * p.dx) / r.h;
    r.nx = (int)std::ceil((p.size.x + 2 * pad) / r.h) + 1;
    r.ny = (int)std::ceil((p.size.y + 2 * pad) / r.h) + 1;
    r.nz = (int)std::ceil((p.size.z + 2 * pad) / r.h) + 1;
    r.bx = (r.nx + BRICK - 1) / BRICK;
    r.by = (r.ny + BRICK - 1) / BRICK;
    r.bz = (r.nz + BRICK - 1) / BRICK;
    r.particle_volume = p.volume;
    r.look = v.look;
    r.width = v.width;
    r.height = v.height;
    r.frame = v.frame;
    r.sphere_count = (int)std::min(v.spheres.size(), (size_t)MAX_SPHERES);
    for (int i = 0; i < r.sphere_count; ++i) r.spheres[i] = v.spheres[(size_t)i];
    r.ball = v.ball;
    r.ball_radius = v.ball_radius;
    r.floor = v.floor;
    r.haze_albedo = v.haze_albedo;
    r.water_radius = v.water.empty() ? 0 : 1.45f * v.water_spacing;
    r.water_volume = v.water_spacing * v.water_spacing * v.water_spacing / 8;
    r.eye = v.camera.eye;
    r.forward = normalize(v.camera.target - v.camera.eye);
    const float half = std::tan(v.camera.fov * PI / 360);
    const Vec3 right = normalize(cross(r.forward, {0, 1, 0}));
    r.up = cross(right, r.forward) * half;
    r.right = right * (half * v.width / v.height);
    r.focus = length(v.camera.target - v.camera.eye);
    r.aperture = v.camera.aperture;
    return r;
}

std::vector<unsigned char> tonemap(const std::vector<Vec3>& image) {
    std::vector<unsigned char> out(image.size() * 3);
    auto encode = [](float x) {
        x = std::max(x, 0.0f) * 0.42f;
        x = clamp01(x * (2.51f * x + 0.03f) / (x * (2.43f * x + 0.59f) + 0.14f));  // Narkowicz ACES fit
        x = x <= 0.0031308f ? 12.92f * x : 1.055f * std::pow(x, 1 / 2.4f) - 0.055f;
        return (unsigned char)std::lround(255 * x);
    };
    for (size_t i = 0; i < image.size(); ++i) {
        out[3 * i] = encode(image[i].x);
        out[3 * i + 1] = encode(image[i].y);
        out[3 * i + 2] = encode(image[i].z);
    }
    return out;
}

namespace {

class CpuRenderer final : public Renderer {
public:
    std::vector<Vec3> render(const Params& params, const std::vector<Vec3>& x,
                             const std::vector<Vec3>& rest, const View& view) override {
        const RenderParams p = make_render_params(params, view);
        cells_.assign((size_t)p.nx * p.ny * p.nz, Cell{0, {0, 0, 0}, 0});
        Cell* cells = cells_.data();
        for (size_t i = 0; i < x.size(); ++i)
            splat(p, x[i], rest[i], view.damp.empty() ? 0.0f : view.damp[i], [cells](long long k, Cell a) {
                cells[k].density += a.density;
                cells[k].rest = cells[k].rest + a.rest;
                cells[k].damp += a.damp;
            });
        bricks_.resize((size_t)p.bx * p.by * p.bz);
        for (size_t b = 0; b < bricks_.size(); ++b) bricks_[b] = brick_max(p, cells, (long long)b);
        haze_.assign(view.haze.empty() ? 0 : cells_.size(), 0.0f);
        haze_bricks_.resize(view.haze.empty() ? 0 : bricks_.size());
        float* haze = haze_.data();
        for (const HazePoint& q : view.haze) splat_haze(p, q, [haze](long long k, float a) { haze[k] += a; });
        for (size_t b = 0; b < haze_bricks_.size(); ++b) haze_bricks_[b] = brick_max(p, haze, (long long)b);
        water_.assign(view.water.empty() ? 0 : cells_.size(), 0.0f);
        water_bricks_.resize(view.water.empty() ? 0 : bricks_.size());
        float* water = water_.data();
        for (Vec3 q : view.water)
            splat_haze(p, HazePoint{q, p.water_radius, p.water_volume}, [water](long long k, float a) { water[k] += a; });
        for (size_t b = 0; b < water_bricks_.size(); ++b) water_bricks_[b] = brick_max(p, water, (long long)b);
        const Scene scene{cells, bricks_.data(), haze_.empty() ? nullptr : haze, haze_bricks_.data(),
                          water_.empty() ? nullptr : water, water_bricks_.data()};
        const size_t count = (size_t)p.width * p.height;
        pixels_.assign(count, Pixel{});
        light_.resize(count);
        next_.resize(count);
        rows(p.height, [&](int y) {
            for (int c = 0; c < p.width; ++c) {
                const size_t i = (size_t)y * p.width + c;
                sample_pixel(p, scene, c, y, 0, view.samples, pixels_[i]);
                light_[i] = resolve(pixels_[i], view.samples);
            }
        });
        for (int level = 0; view.denoise && level < DENOISE_LEVELS; ++level) {
            rows(p.height, [&](int y) {
                for (int c = 0; c < p.width; ++c)
                    next_[(size_t)y * p.width + c] = atrous(p, pixels_.data(), light_.data(), c, y, 1 << level);
            });
            std::swap(light_, next_);
        }
        std::vector<Vec3> image(count);
        for (size_t i = 0; i < count; ++i) image[i] = mulv(light_[i].light, demodulator(pixels_[i].albedo));
        return image;
    }

    // Runs fn(row) on every core.
    template <class Fn>
    static void rows(int height, Fn fn) {
        const int workers = (int)std::max(1u, std::thread::hardware_concurrency());
        std::vector<std::thread> pool;
        for (int w = 0; w < workers; ++w)
            pool.emplace_back([=] {
                for (int y = w; y < height; y += workers) fn(y);
            });
        for (auto& t : pool) t.join();
    }

private:
    std::vector<Cell> cells_;
    std::vector<float> bricks_, haze_, haze_bricks_, water_, water_bricks_;
    std::vector<Pixel> pixels_;
    std::vector<Filtered> light_, next_;
};

}  // namespace

std::unique_ptr<Renderer> make_cpu_renderer() { return std::make_unique<CpuRenderer>(); }

#ifndef MPMLAB_CUDA
std::unique_ptr<Renderer> make_cuda_renderer() {
    throw std::runtime_error("this build has no CUDA backend");
}
#endif

}  // namespace mpm
