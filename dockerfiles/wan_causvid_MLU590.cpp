#include <algorithm>
#include <cfenv>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <immintrin.h>
// BF16 products are exact in float32. Align each octet and the accumulator
// to a common grid, then convert the integer sum toward zero.
static inline int exponent(float x) {
    uint32_t b;
    std::memcpy(&b, &x, 4);
    return int((b >> 23) & 255) - 127;
}
extern "C" void text_mm(const float *a, const float *b, float *c, int rows, int cols, int k) {
#pragma omp parallel num_threads(4)
    {
        int saved = std::fegetround();
        std::fesetround(FE_TOWARDZERO);
#pragma omp for schedule(static)
        for (int j = 0; j < cols; j++)
            for (int i = 0; i < rows; i++) {
                auto x = a + i * k;
                auto w = b + j * k;
                float acc = 0;
                for (int l = 0; l < k; l += 8) {
                    int e = std::max(-99, exponent(acc));
                    for (int t = l; t < l + 8; t++)
                        e = std::max(e, exponent(x[t]) + exponent(w[t]));
                    float unit = std::ldexp(1.f, e - 24), inv = 1.f / unit;
                    int s = int(acc * inv);
                    for (int t = l; t < l + 8; t++)
                        s += int((x[t] * w[t]) * inv);
                    acc = float(s) * unit;
                }
                c[i * cols + j] = acc;
            }
        std::fesetround(saved);
    }
}

using V = __m256;
using I = __m256i;
extern "C" void project(int inner, int width, int m, const float *x, const float *w, float *out) {

    // Keep the reduction order for both a single row and a packed weight tile.
    float *packed = nullptr;
    if (m >= 32 && size_t(inner) * width >= 262144)
        packed = static_cast<float *>(_mm_malloc(size_t(inner) * width * sizeof(float), 64));
#pragma omp parallel num_threads(4)
    {
        unsigned old = _mm_getcsr();
        _MM_SET_ROUNDING_MODE(_MM_ROUND_TOWARD_ZERO);
        const I mask = _mm256_set1_epi32(0x7f800000);
        auto exponent = [mask](V v) { return _mm256_and_si256(_mm256_castps_si256(v), mask); };
        if (packed) {
#pragma omp for schedule(static)
            for (int cb = 0; cb < width; cb += 128)
                for (int j = 0; j < inner; j++)
                    for (int c = cb; c < cb + 128 && c < width; c += 8)
                        _mm256_store_ps(packed + size_t(c) * inner + j * 8,
                                        _mm256_loadu_ps(w + size_t(j) * width + c));
        }
#pragma omp for schedule(static)
        for (int ib = 0; ib < m; ib += 16) {
            for (int c = 0; c < width; c += 8)
                for (int i = ib; i < ib + 16 && i < m; i++) {
                    V acc = _mm256_loadu_ps(out + i * width + c);
                    for (int j = 0; j < inner; j += 8) {
                        V p[8];
                        I mx = _mm256_max_epi32(exponent(acc), _mm256_set1_epi32(47 << 23));
                        for (int k = 0; k < 8; k++) {
                            V a = _mm256_set1_ps(x[i * inner + j + k]),
                              b = packed ? _mm256_load_ps(packed + size_t(c) * inner + (j + k) * 8)
                                         : _mm256_loadu_ps(w + size_t(j + k) * width + c);
                            p[k] = _mm256_mul_ps(a, b);
                            V scale = _mm256_mul_ps(_mm256_castsi256_ps(exponent(a)),
                                                    _mm256_castsi256_ps(exponent(b)));
                            mx = _mm256_max_epi32(mx, exponent(scale));
                        }
                        V scale = _mm256_castsi256_ps(
                            _mm256_sub_epi32(_mm256_set1_epi32(int(278u << 23)), mx));
                        I z = _mm256_cvttps_epi32(_mm256_mul_ps(acc, scale));
                        for (int k = 0; k < 8; k++)
                            z = _mm256_add_epi32(z,
                                                 _mm256_cvttps_epi32(_mm256_mul_ps(p[k], scale)));
                        acc = _mm256_mul_ps(
                            _mm256_cvtepi32_ps(z),
                            _mm256_castsi256_ps(_mm256_sub_epi32(mx, _mm256_set1_epi32(24 << 23))));
                    }
                    _mm256_storeu_ps(out + i * width + c, acc);
                }
        }
        _mm_setcsr(old);
    }
    _mm_free(packed);
}
