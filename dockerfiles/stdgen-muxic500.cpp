#include <algorithm>
#include <cmath>
#include <cstdint>
#include <limits>
#include <vector>
extern "C" void raster(int h, int w, int n, const float *v, const int *fx,
                       const unsigned char *quant, const unsigned char *valid, const float *lo,
                       const float *hi, const float *grid, int *id) {
    std::vector<float> depth(h * w, INFINITY);
    std::fill_n(id, h * w, -1);
    for (int face = 0; face < n; face++, v += 12, fx += 6, lo += 2, hi += 2) {
        if (!valid[face])
            continue;
        int l = 0, t = 0, r = w - 1, b = h - 1;
        if (v[3] > 0 && v[7] > 0 && v[11] > 0) {
            l = (int)ceilf(std::min(float(w), std::max(0.f, lo[0] - .5f)));
            t = (int)ceilf(std::min(float(h), std::max(0.f, lo[1] - .5f)));
            r = (int)floorf(std::min(float(w - 1), std::max(-1.f, hi[0] - .5f)));
            b = (int)floorf(std::min(float(h - 1), std::max(-1.f, hi[1] - .5f)));
            if (!quant[face]) {
                l = l / 32 * 32;
                t = t / 32 * 32;
                r = r < 0 ? -1 : std::min(w - 1, r / 32 * 32 + 31);
                b = b < 0 ? -1 : std::min(h - 1, b / 32 * 32 + 31);
            }
        }
        for (int y = t; y <= b; y++)
            for (int x = l; x <= r; x++) {
                const int k = y * w + x;
                float qx[3], qy[3], a[3];
                int ix[3], iy[3], m[3];
                for (int j = 0; j < 3; j++) {
                    qx[j] = v[4 * j] - v[4 * j + 3] * grid[k * 2];
                    qy[j] = v[4 * j + 1] - v[4 * j + 3] * grid[k * 2 + 1];
                    ix[j] = fx[2 * j] - 16 * x - 8;
                    iy[j] = fx[2 * j + 1] - 16 * y - 8;
                }
                for (int j = 0; j < 3; j++) {
                    int p = (j + 1) % 3, z = (j + 2) % 3;
                    a[j] = qx[p] * qy[z] - qy[p] * qx[z];
                    m[j] = ix[p] * iy[z] - iy[p] * ix[z];
                }
                float total = a[0] + a[1] + a[2], clip = a[0] * v[3] + a[1] * v[7] + a[2] * v[11],
                      d;
                if (!((total > 0 && clip > 0) || (total < 0 && clip < 0)))
                    continue;
                if (quant[face]) {
                    int s = m[0] + m[1] + m[2], o = s >= 0 ? 1 : -1;
                    bool ok = s != 0;
                    for (int j = 0; j < 3 && ok; j++) {
                        int p = (j + 1) % 3, z = (j + 2) % 3, dx = o * (ix[z] - ix[p]),
                            dy = o * (iy[z] - iy[p]);
                        ok = m[j] * o > 0 || (m[j] == 0 && (dy < 0 || (dy == 0 && dx > 0)));
                    }
                    if (!ok)
                        continue;
                    d = float(m[0]) / s * (v[2] / v[3]) + float(m[1]) / s * (v[6] / v[7]) +
                        float(m[2]) / s * (v[10] / v[11]);
                } else {
                    if (!((a[0] >= 0 && a[1] >= 0 && a[2] >= 0) ||
                          (a[0] <= 0 && a[1] <= 0 && a[2] <= 0)))
                        continue;
                    d = (a[0] * v[2] + a[1] * v[6] + a[2] * v[10]) / clip;
                }
                if (d >= -1 && d <= 1 && d <= depth[k]) {
                    depth[k] = d;
                    id[k] = face;
                }
            }
    }
}
