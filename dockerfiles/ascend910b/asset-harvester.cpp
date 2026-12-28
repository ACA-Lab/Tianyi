// CPU pinhole rasterization for the calibrated single-camera RGB+ED benchmark.
#include <algorithm>
#include <cmath>
#include <vector>

struct Splat {
    float x, y, a, b, c, o, z, r, g, bl;
    int x0, x1, y0, y1;
};

extern "C" int render(int n, int width, int height, float zmin, float zmax, const float *xyz,
                      const float *quat, const float *scale, const float *opacity,
                      const float *rgb, const float *view, const float *K, const float *bg,
                      float *pixels, float *alpha) {
    constexpr int tile = 16;
    const int nx = (width + tile - 1) / tile, ny = (height + tile - 1) / tile;
    const float fx = K[0], fy = K[4], cx = K[2], cy = K[5];
    std::vector<Splat> list;
    list.reserve(n);
    for (int i = 0; i < n; ++i) {
        const float *p = xyz + 3 * i;
        const float *q = quat + 4 * i;
        const float *s = scale + 3 * i;
        float pt[3]{};
        for (int j = 0; j < 3; ++j) {
            const float *v = view + 4 * j;
            pt[j] = v[0] * p[0] + v[1] * p[1] + v[2] * p[2] + v[3];
        }
        float Z = pt[2];
        if (Z < zmin || Z > zmax || opacity[i] < 1.f / 255.f) {
            continue;
        }
        float norm = 1.f / std::sqrt(q[0] * q[0] + q[1] * q[1] + q[2] * q[2] + q[3] * q[3]);
        float w = q[0] * norm, x = q[1] * norm, y = q[2] * norm, z = q[3] * norm;
        float rot[3][3] = {
            {1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)},
            {2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)},
            {2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)}};
        float R[3][3]{};
        for (int j = 0; j < 3; ++j) {
            for (int k = 0; k < 3; ++k) {
                R[j][k] = (view[4 * j] * rot[0][k] + view[4 * j + 1] * rot[1][k] +
                           view[4 * j + 2] * rot[2][k]) *
                          s[k];
            }
        }
        float iz = 1.f / Z, u = pt[0] * iz, v = pt[1] * iz;
        float mx = fx * u + cx, my = fy * v + cy;
        u = std::clamp(u, -(cx + .15f * width) / fx, (width - cx + .15f * width) / fx);
        v = std::clamp(v, -(cy + .15f * height) / fy, (height - cy + .15f * height) / fy);
        float a = .3f, b = 0.f, c = .3f;
        for (int k = 0; k < 3; ++k) {
            float ax = fx * iz * (R[0][k] - u * R[2][k]),
                  ay = fy * iz * (R[1][k] - v * R[2][k]);
            a += ax * ax;
            b += ax * ay;
            c += ay * ay;
        }
        float det = a * c - b * b;
        if (!(det > 0)) {
            continue;
        }
        float extension = std::min(3.33f, std::sqrt(2.f * std::log(opacity[i] * 255.f)));
        float rx = std::ceil(extension * std::sqrt(a)),
              ry = std::ceil(extension * std::sqrt(c));
        if (mx + rx <= 0 || my + ry <= 0 || mx - rx >= width || my - ry >= height) {
            continue;
        }
        int x0 = std::max(0, int(std::floor((mx - rx) / tile))),
            x1 = std::min(nx, int(std::ceil((mx + rx) / tile)));
        int y0 = std::max(0, int(std::floor((my - ry) / tile))),
            y1 = std::min(ny, int(std::ceil((my + ry) / tile)));
        list.push_back({mx, my, c / det, -b / det, a / det, opacity[i], Z, rgb[3 * i],
                        rgb[3 * i + 1], rgb[3 * i + 2], x0, x1, y0, y1});
    }
    std::stable_sort(list.begin(), list.end(),
                     [](const Splat &a, const Splat &b) { return a.z < b.z; });
    std::vector<std::vector<int>> buckets(nx * ny);
    for (int i = 0; i < (int)list.size(); i++) {
        auto &s = list[i];
        for (int y = s.y0; y < s.y1; y++) {
            for (int x = s.x0; x < s.x1; x++) {
                buckets[y * nx + x].push_back(i);
            }
        }
    }
#pragma omp parallel for schedule(dynamic, 1)
    for (int t = 0; t < nx * ny; ++t) {
        const int left = t % nx * tile, top = t / nx * tile;
        for (int j = top; j < std::min(height, top + tile); j++) {
            for (int i = left; i < std::min(width, left + tile); i++) {
                float T = 1.f, r = 0, g = 0, b = 0, d = 0;
                for (int index : buckets[t]) {
                    const Splat &s = list[index];
                    float x = s.x - (i + .5f), y = s.y - (j + .5f);
                    float sigma = .5f * (s.a * x * x + s.c * y * y) + s.b * x * y;
                    if (sigma < 0) {
                        continue;
                    }
                    float al = std::min(.999f, s.o * std::exp(-sigma));
                    if (al < 1.f / 255.f) {
                        continue;
                    }
                    float next = T * (1 - al);
                    if (next <= 1.e-4f) {
                        break;
                    }
                    float k = al * T;
                    r += s.r * k;
                    g += s.g * k;
                    b += s.bl * k;
                    d += s.z * k;
                    T = next;
                }
                int index = j * width + i;
                alpha[index] = 1 - T;
                float *px = pixels + index * 4;
                px[0] = r + T * bg[0];
                px[1] = g + T * bg[1];
                px[2] = b + T * bg[2];
                px[3] = d / std::max(1 - T, 1.e-10f);
            }
        }
    }
    return int(list.size());
}
