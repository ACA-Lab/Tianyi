// CPU forward compositing for SHARP's one-view, classic RGB+D renderer.
// Inputs in original Gaussian order after visibility culling.
#include <algorithm>
#include <cmath>
#include <numeric>
#include <vector>

struct Splat {
    float x, y, z, a, b, c, alpha, rgb[3], rx, ry;
};
static_assert(sizeof(Splat) == 12 * sizeof(float));

extern "C" void composite(const Splat *p, int n, int w, int h, float *out) {
    const int nx = (w + 15) / 16, ny = (h + 15) / 16, plane = w * h;
    std::vector<int> order(n);
    std::iota(order.begin(), order.end(), 0);
    std::stable_sort(order.begin(), order.end(),
                     [p](int i, int j) { return p[i].z < p[j].z; });
    std::vector<std::vector<int>> bins(nx * ny);
    for (int i : order) {
        const Splat &g = p[i];
        const int left = std::max(0.f, std::floor((g.x - g.rx) / 16));
        const int right = std::min(float(nx), std::ceil((g.x + g.rx) / 16));
        const int top = std::max(0.f, std::floor((g.y - g.ry) / 16));
        const int bottom = std::min(float(ny), std::ceil((g.y + g.ry) / 16));
        for (int r = top; r < bottom; r++) {
            for (int s = left; s < right; s++) {
                bins[r * nx + s].push_back(i);
            }
        }
    }
#pragma omp parallel for schedule(dynamic, 8)
    for (int tile = 0; tile < nx * ny; tile++) {
        int x0 = (tile % nx) * 16, y0 = (tile / nx) * 16;
        for (int y = y0; y < std::min(y0 + 16, h); y++) {
            for (int x = x0; x < std::min(x0 + 16, w); x++) {
                float T = 1, rgb[3] = {}, depth = 0;
                for (int i : bins[tile]) {
                    const Splat &g = p[i];
                    const float dx = g.x - (x + 0.5f), dy = g.y - (y + 0.5f);
                    const float sigma =
                        0.5f * (g.a * dx * dx + g.c * dy * dy) + g.b * dx * dy;
                    const float alpha = std::min(0.999f, g.alpha * std::exp(-sigma));
                    if (sigma < 0 || alpha < 1.f / 255.f) {
                        continue;
                    }
                    const float next = T * (1 - alpha);
                    if (next <= 1.e-4f) {
                        break;
                    }
                    const float weight = T * alpha;
                    for (int k = 0; k < 3; k++) {
                        rgb[k] += weight * g.rgb[k];
                    }
                    depth += weight * g.z;
                    T = next;
                }
                int pix = y * w + x;
                for (int k = 0; k < 3; k++) {
                    out[k * plane + pix] = rgb[k];
                }
                out[3 * plane + pix] = depth;
                out[4 * plane + pix] = 1.f - T;
            }
        }
    }
}
