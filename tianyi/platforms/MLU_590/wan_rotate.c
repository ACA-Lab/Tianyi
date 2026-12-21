// Each pair is one complex128 product. No fast-math or contraction.
// Type codes: 0 for FP32, 1 for BF16, 2 for FP16.
#include <immintrin.h>
#include <stdint.h>

void rotate(const void *in, const double *phase, void *out, int rows,
            int seq, int heads, int dim, int input_type, int output_type) {
    #pragma omp parallel for schedule(static)
    for (int r = 0; r < rows; ++r) {
        const double *p = phase + (r % seq) * dim;
        for (int h = 0; h < heads; ++h) {
            long base = ((long)r * heads + h) * dim;
            for (int j = 0; j < dim; j += 4) {
                long k = base+j;
                __m128 a;
#ifdef __F16C__
                if (input_type == 2) {
                    __m128i packed = _mm_loadl_epi64((const __m128i *)((const uint16_t *)in + k));
                    a = _mm_cvtph_ps(packed);
                } else
#endif
                if (input_type == 1) {
                    __m128i bits = _mm_loadl_epi64((const __m128i *)((const uint16_t *)in + k));
                    a = _mm_castsi128_ps(_mm_slli_epi32(_mm_cvtepu16_epi32(bits),16));
                } else {
                    a = _mm_loadu_ps((const float *)in+k);
                }
                __m256d x = _mm256_cvtps_pd(a);
                __m256d w = _mm256_loadu_pd(p+j);
                __m256d u = _mm256_mul_pd(x, _mm256_movedup_pd(w));
                __m256d v = _mm256_mul_pd(_mm256_permute_pd(x,5),_mm256_permute_pd(w,15));
                __m128 z = _mm256_cvtpd_ps(_mm256_addsub_pd(u,v));
#ifdef __F16C__
                if (output_type == 2) {
                    __m128i packed = _mm_cvtps_ph(z, _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);
                    _mm_storel_epi64((__m128i *)((uint16_t *)out+k), packed);
                } else
#endif
                if (output_type == 1) {
                    __m128i f = _mm_castps_si128(z);
                    __m128i even = _mm_and_si128(_mm_srli_epi32(f,16),_mm_set1_epi32(1));
                    __m128i bias = _mm_add_epi32(even,_mm_set1_epi32(32767));
                    __m128i hi = _mm_srli_epi32(_mm_add_epi32(f,bias),16);
                    hi = _mm_blendv_epi8(hi,_mm_set1_epi32(0xffff),_mm_castps_si128(_mm_cmpunord_ps(z,z)));
                    _mm_storel_epi64((__m128i *)((uint16_t *)out+k),_mm_packus_epi32(hi,hi));
                } else {
                    _mm_storeu_ps((float *)out+k,z);
                }
            }
        }
    }
}
