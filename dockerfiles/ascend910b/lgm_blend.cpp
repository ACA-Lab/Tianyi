// CPU forward pass for ashawkey/diff-gaussian-rasterization at 8829d14f.
// pixelSplat uses the same front-to-back pass on black (dcharatan, 1250c420).
// See LGM_RASTER_LICENSE.md for the Gaussian-Splatting license.
#include <algorithm>
#include <cmath>
#include <vector>

namespace {
constexpr int tile_size = 16;
constexpr float minimum_alpha = 1.0f / 255.0f;

struct Splat {
    float x, y;
    float xx, xy, yy;
    float opacity, radius;
    float color[3];
};
static_assert(sizeof(Splat) == 10 * sizeof(float));

template <bool white_background>
void composite(const Splat* splats, int count, int width, float* image) {
    const int side = width / tile_size;
    std::vector<std::vector<int>> tiles(side * side);
    auto tile = [side](float position) {
        return std::clamp(static_cast<int>(position / tile_size), 0, side);
    };

    // The projection supplies splats in increasing depth order.
    for (int i = 0; i < count; ++i) {
        const Splat& s = splats[i];
        if (s.opacity < minimum_alpha) continue;
        const int end_y = tile(s.y + s.radius + 15);
        const int end_x = tile(s.x + s.radius + 15);
        for (int y = tile(s.y - s.radius); y < end_y; ++y) {
            for (int x = tile(s.x - s.radius); x < end_x; ++x) {
                tiles[y * side + x].push_back(i);
            }
        }
    }

    #pragma omp parallel for schedule(dynamic)
    for (int t = 0; t < side * side; ++t) {
        for (int k = 0; k < tile_size * tile_size; ++k) {
            const int x = (t % side) * tile_size + k % tile_size;
            const int y = (t / side) * tile_size + k / tile_size;
            float* rgb = image + 3 * (y * width + x);
            float transmittance = 1.0f;
            for (int index : tiles[t]) {
                const Splat& s = splats[index];
                const float u = s.x - x, v = s.y - y;
                const float power = -0.5f * (s.xx * u * u + s.yy * v * v) - s.xy * u * v;
                if (power > 0) continue;
                const float alpha = std::min(0.99f, s.opacity * std::exp(power));
                if (alpha < minimum_alpha) continue;
                const float next = transmittance * (1 - alpha);
                if (next < 1e-4f) break;
                for (int c = 0; c < 3; ++c) {
                    rgb[c] += s.color[c] * alpha * transmittance;
                }
                transmittance = next;
            }
            if constexpr (white_background) {
                for (int c = 0; c < 3; ++c) rgb[c] += transmittance;
            }
        }
    }
}
}  // namespace

extern "C" void blend(const Splat* splats, int count, int width, float* image) {
    composite<true>(splats, count, width, image);
}

extern "C" void blend_black(const Splat* splats, int count, int width, float* image) {
    composite<false>(splats, count, width, image);
}
