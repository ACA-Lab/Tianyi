// Each pair is one complex128 product. No fast-math or contraction.
// Input BF16 or FP32. Store FP64 and let the original Torch cast round to target dtype.
#include <immintrin.h>
#include <stdint.h>

void rotate(const void *in, const double *phase, double *out, int rows,
            int heads, int dim, int bf_input) {
    #pragma omp parallel for schedule(static)
    for (int r = 0; r < rows; ++r) {
        const double *p = phase + (long)r * dim;
        for (int h = 0; h < heads; ++h) {
            long base = ((long)r * heads + h) * dim;
            for (int j = 0; j < dim; j += 4) {
                long k = base+j;
                __m128 a;
                if (bf_input) {
                    __m128i bits = _mm_loadl_epi64((const __m128i *)((const uint16_t *)in + k));
                    a = _mm_castsi128_ps(_mm_slli_epi32(_mm_cvtepu16_epi32(bits),16));
                } else {
                    a = _mm_loadu_ps((const float *)in+k);
                }
                __m256d x = _mm256_cvtps_pd(a);
                __m256d w = _mm256_loadu_pd(p+j);
                __m256d u = _mm256_mul_pd(x, _mm256_movedup_pd(w));
                __m256d v = _mm256_mul_pd(_mm256_permute_pd(x,5),_mm256_permute_pd(w,15));
                _mm256_storeu_pd(out + k, _mm256_addsub_pd(u,v));
            }
        }
    }
}
