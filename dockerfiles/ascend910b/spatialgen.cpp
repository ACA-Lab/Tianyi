// CPU point splatting and alpha compositing for the two SpatialGen passes.
#include <algorithm>
#include <cmath>
#include <cstdint>
#include "pytorch3d/csrc/rasterize_points/rasterization_utils.h"
extern "C" void raster(const float *xyz, const float *radii, int P, int W, int K, int *idx,
                       float *zbuf, float *dists) {
    for (int p = 0; p < P; ++p) {
        const float x = xyz[3 * p], y = xyz[3 * p + 1], z = xyz[3 * p + 2], r = radii[p];
        if (!(z >= 0) || !(std::abs(x) < 1.f + r && std::abs(y) < 1.f + r))
            continue;
        const int i0 = int((1.f - x) * W / 2), j0 = int((1.f - y) * W / 2),
                  b = int(std::ceil(r * W / 2)) + 1;
        for (int j = std::max(j0 - b, 0); j <= std::min(j0 + b, W - 1); ++j) {
            const float dy = y - PixToNonSquareNdc(W - 1 - j, W, W);
            for (int i = std::max(i0 - b, 0); i <= std::min(i0 + b, W - 1); ++i) {
                const float dx = x - PixToNonSquareNdc(W - 1 - i, W, W), d = dx * dx + dy * dy;
                if (d >= r * r)
                    continue;
                int h = (j * W + i) * K, t = h + K;
                while (h < t && idx[h] >= 0 && zbuf[h] <= z)
                    ++h;
                if (h == t)
                    continue;
                for (int k = t - 1; k > h; --k) {
                    idx[k] = idx[k - 1];
                    zbuf[k] = zbuf[k - 1];
                    dists[k] = dists[k - 1];
                }
                idx[h] = p;
                zbuf[h] = z;
                dists[h] = d;
            }
        }
    }
}
extern "C" void composite(const float *rgb, const float *alpha, const int64_t *idx, int P, int C,
                          int area, int K, float *out) {
    for (int i = 0; i < area; ++i) {
        float a = 1;
        for (int k = 0; k < K; ++k) {
            int h = k * area + i;
            int64_t p = idx[h];
            if (p < 0)
                continue;
            for (int c = 0; c < C; ++c)
                out[c * area + i] += a * alpha[h] * rgb[c * P + p];
            a *= 1.f - alpha[h];
        }
    }
}
