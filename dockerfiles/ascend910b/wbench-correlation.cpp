// CPU inference equivalent of DROID indexed and local correlation kernels.
// The spatial channel order is x first, y second as in both original kernels.
#include <cmath>
#include <cstddef>
extern "C" void correlation(const float *a, const float *b, const float *coords, float *out,
                            int N, int H, int W, int h, int w, int C, int S, int r) {
    const int HW = H * W, d = 2 * r + 1;
#pragma omp parallel for schedule(static)
    for (int id = 0; id < N * S * HW; id++) {
        int n = id / (S * HW), p = id % HW;
        float x = coords[2 * id], y = coords[2 * id + 1];
        if (!(x > -r - 1 && x < w + r && y > -r - 1 && y < h + r))
            continue;
        const int x0 = std::floor(x), y0 = std::floor(y);
        const float dx = x - x0, dy = y - y0;
        float *dst = out + size_t(id / HW) * d * d * HW + p;
        for (int i = 0; i <= d; i++) {
            int xx = x0 - r + i;
            if (xx < 0 || xx >= w)
                continue;
            for (int j = 0; j <= d; j++) {
                int yy = y0 - r + j;
                if (yy < 0 || yy >= h)
                    continue;
                float v = 0;
                if (C) {
                    const float *aa = a + (size_t(n) * HW + p) * C,
                                *bb = b + ((size_t(n) * h + yy) * w + xx) * C;
#pragma omp simd reduction(+ : v)
                    for (int k = 0; k < C; k++)
                        v += aa[k] * bb[k];
                } else {
                    v = a[((size_t(n) * HW + p) * h + yy) * w + xx];
                }
                if (i > 0 && j > 0)
                    dst[((i - 1) * d + j - 1) * HW] += v * (dx * dy);
                if (i > 0 && j < d)
                    dst[((i - 1) * d + j) * HW] += v * (dx * (1 - dy));
                if (i < d && j > 0)
                    dst[(i * d + j - 1) * HW] += v * ((1 - dx) * dy);
                if (i < d && j < d)
                    dst[(i * d + j) * HW] += v * ((1 - dx) * (1 - dy));
            }
        }
    }
}
