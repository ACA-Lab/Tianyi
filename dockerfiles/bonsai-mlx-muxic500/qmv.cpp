#include <cstdint>
#include <immintrin.h>
using bf = uint16_t;
static inline __m512 load16(const bf *p) {
    return _mm512_castsi512_ps(
        _mm512_slli_epi32(_mm512_cvtepu16_epi32(_mm256_loadu_si256((const __m256i *)p)), 16));
}
static inline __m512 round16(__m512 f) {
    return _mm512_castsi512_ps(
        _mm512_slli_epi32(_mm512_cvtepu16_epi32((__m256i)_mm512_cvtneps_pbh(f)), 16));
}
// Each column stripe corresponds to one MLX warp lane. Reduce 16 values
// in lane order and then combine the 32 partial sums at halving strides.
extern "C" void run(const bf *x, const bf *w, bf *y, int m, int n, int k, int threads) {
#pragma omp parallel for schedule(static) num_threads(threads)
    for (int j = 0; j < n; j++) {
        for (int i = 0; i < m; i += 4) {
            alignas(64) float tmp[4][32];
            int r = m - i < 4 ? m - i : 4;
            for (int h = 0; h < 32; h++) {
                __m512 v[4] = {};
                for (int c = h * 16; c < k; c += 512) {
                    auto b = load16(w + j * k + c);
                    for (int t = 0; t < r; t++)
                        v[t] = round16(_mm512_fmadd_ps(load16(x + (i + t) * k + c), b, v[t]));
                }
                for (int t = 0; t < r; t++) {
                    alignas(64) float vals[16];
                    _mm512_store_ps(vals, v[t]);
                    float u = 0;
                    for (float a : vals)
                        u += a;
                    tmp[t][h] = u;
                }
            }
            for (int t = 0; t < r; t++) {
                for (int stride = 16; stride; stride >>= 1)
                    for (int s = 0; s < stride; s++)
                        tmp[t][s] += tmp[t][s + stride];
                y[(i + t) * n + j] =
                    (bf)_mm_extract_epi16((__m128i)_mm_cvtneps_pbh(_mm_set1_ps(tmp[t][0])), 0);
            }
        }
    }
}
