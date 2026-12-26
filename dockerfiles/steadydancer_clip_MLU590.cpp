#include <algorithm>
#include <cmath>
static inline float c1(float x) {
    constexpr float a = -.75f;
    return ((a + 2) * x - (a + 3)) * x * x + 1;
}
static inline float c2(float x) {
    constexpr float a = -.75f;
    return ((a * x - 5 * a) * x + 8 * a) * x - 4 * a;
}
static inline float interp(float a, float b, float c, float d, float t) {
    float u = 1.f - t;
    return a * c2(t + 1.f) + b * c1(t) + c * c1(u) + d * c2(u + 1.f);
}
extern "C" void resize_clip(const float *x, float *y) {
    for (int h = 0; h < 224; h++)
        for (int w = 0; w < 224; w++) {
            float i = std::fma(480.f / 224.f, h + .5f, -.5f),
                  j = std::fma(832.f / 224.f, w + .5f, -.5f);
            int a = int(i), b = int(j);
            float z[4];
            for (int k = 0; k < 4; k++) {
                auto row = x + std::clamp(a + k - 1, 0, 479) * 832;
                z[k] = interp(row[std::max(0, b - 1)], row[b], row[b + 1],
                              row[std::min(831, b + 2)], j - b);
            }
            y[h * 224 + w] = interp(z[0], z[1], z[2], z[3], i - a);
        }
}
