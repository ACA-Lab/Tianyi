#include "coeff.h"
#include <cmath>
#include <cstdint>
#include <cstring>

template <int N> float horner(float t, const float (&a)[N]) {
    float y = a[0];
    for (int j = 1; j < N; ++j)
        y = std::fma(y, t, a[j]);
    return y;
}
static float inverse(float u) {
    float h = -std::log2(std::fma(-u, u, 1.f));
    if (h <= cutoff)
        return u * horner(h, body);
    float r = float(1. / std::sqrt(double(h)));
    return std::copysign(horner(r, tail) * (1.f / r), u);
}
static float gaussian(uint32_t v) {
    constexpr float lim = 0x1.fffffep-1f;
    float u = std::fmin(float(v) * 0x1p-32f, lim) * 2.f - lim;
    return inverse(u) * 0x1.6a09e6p0f;
}
extern "C" void mlx_norm(uint64_t seed, uint32_t n, float *output, uint32_t *words) {
    constexpr unsigned rot[8] = {13, 15, 26, 6, 17, 29, 16, 24};
    const uint32_t hi = seed >> 32, lo = seed, key[] = {hi, lo, hi ^ lo ^ 0x1bd11bdau};
    uint32_t split = n / 2 + n % 2;
    for (uint32_t i = 0; i < split; ++i) {
        uint32_t j = i + split, x = i + hi, y = (j < n ? j : 0) + lo;
        for (int round = 0; round < 20; ++round) {
            unsigned shift = rot[round % 8];
            x += y;
            y = ((y << shift) | (y >> (32 - shift))) ^ x;
            if (round % 4 == 3) {
                unsigned k = (round + 1) / 4;
                x += key[k % 3];
                y += key[(k + 1) % 3] + k;
            }
        }
        if (words)
            words[i] = x;
        output[i] = gaussian(x);
        if (j < n) {
            if (words)
                words[j] = y;
            output[j] = gaussian(y);
        }
    }
}
