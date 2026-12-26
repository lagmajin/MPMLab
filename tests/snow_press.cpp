#include "mpmlab/materials.h"
#include <cmath>
#include <cstdio>
using namespace mpm;

// Confined axial strain. First crossing of 3 kPa nominal compressive stress.
// For F_total=diag(1,L,1), P_yy=tau_yy/L, and the lateral area stays fixed.
static float crossing(const char *name, const Material &m) {
    Mat3 fe = identity3();
    float state = 0, previous = 1;
    for (int i = 1; i <= 800; ++i) {
        float length = 1 - i * .0005f;
        fe.m[1][1] *= length / previous;
        auto tau = update_stress(m, zero3(), .001f, fe, state);
        float jp = 1 + state;
        if (!(std::abs(fe.m[1][1] * jp - length) < .0001f))
            return -1;
        float stress = -tau.m[1][1] / length;
        if (stress >= 3000) {
            float h = snow_hardening(m, state);
            std::printf("%s strain_pct=%.3f plastic_pct=%.3f factor=%.4f pressure_pa=%.2f\n", name,
                        100 * (1 - length), -100 * state, h, stress);
            return 1 - length;
        }
        previous = length;
    }
    return -1;
}

int main() {
    float fresh = crossing("fresh", make_snow(35000, .2f, 150));
    float packed = crossing("packed", make_snow(140000, .2f, 400));
    float wet = crossing("wet", make_snow(70000, .2f, 430));
    return !(fresh > wet && wet > packed && packed > 0);
}
