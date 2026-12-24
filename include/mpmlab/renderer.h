#pragma once
#include <memory>
#include <vector>

#include "mpmlab/render_kernels.h"
#include "mpmlab/solver.h"

namespace mpm {

struct View {
    Look look;
    Camera camera;
    int width, height, samples, frame;
    bool denoise;
    Vec3 ball;
    float ball_radius;
    Vec3 floor = {0.23f, 0.235f, 0.25f};
    std::vector<HazePoint> haze;  // dust; may be empty
    Vec3 haze_albedo;
    std::vector<float> damp;      // per particle, or empty for dry
    std::vector<Vec3> water;      // water particles; may be empty
    float water_spacing;          // cell size of the water solver, 8 particles per cell
    std::vector<Sphere> spheres;  // at most MAX_SPHERES
};

class Renderer {
public:
    virtual ~Renderer() = default;
    // rest[i] is where particle i started. Returns linear RGB, top row first.
    virtual std::vector<Vec3> render(const Params&, const std::vector<Vec3>& x,
                                     const std::vector<Vec3>& rest, const View&) = 0;
};

std::unique_ptr<Renderer> make_cpu_renderer();
std::unique_ptr<Renderer> make_cuda_renderer();  // throws if built without CUDA

RenderParams make_render_params(const Params&, const View&);
// Filmic curve and sRGB encoding, 8 bits per channel.
std::vector<unsigned char> tonemap(const std::vector<Vec3>& image);

}  // namespace mpm
