#include <immintrin.h>

static inline __m512i exponent(__m512 value) {
    return _mm512_and_si512(_mm512_castps_si512(value), _mm512_set1_epi32(0x7f800000));
}

// Accumulate eight products at a common exponent. Truncate before summing
// and again when converting the integer sum back to float.
static inline __m512 accumulate(__m512 acc, const float *x, const float *w, int stride) {
    __m512 products[8];
    __m512 peak = _mm512_abs_ps(acc);
    for (int i = 0; i < 8; ++i) {
        __m512 a = _mm512_set1_ps(x[i]);
        __m512 b = _mm512_loadu_ps(w + i * stride);
        products[i] = _mm512_mul_ps(b, a);
        __m512 base = _mm512_mul_ps(_mm512_castsi512_ps(exponent(b)),
                                    _mm512_castsi512_ps(exponent(a)));
        peak = _mm512_max_ps(peak, base);
    }
    __m512i exp = exponent(_mm512_max_ps(peak, _mm512_set1_ps(0x1p-80f)));
    __m512 scale = _mm512_castsi512_ps(_mm512_sub_epi32(_mm512_set1_epi32(278u << 23), exp));
    __m512 step = _mm512_castsi512_ps(_mm512_sub_epi32(exp, _mm512_set1_epi32(24 << 23)));
    __m512i sum = _mm512_cvttps_epi32(_mm512_mul_ps(acc, scale));
    for (auto product : products) {
        sum = _mm512_add_epi32(sum, _mm512_cvttps_epi32(_mm512_mul_ps(product, scale)));
    }
    return _mm512_mul_ps(_mm512_cvt_roundepi32_ps(sum, _MM_FROUND_TO_ZERO | _MM_FROUND_NO_EXC), step);
}

extern "C" void batched_mm(int batch, int rows, int width, int cols,
                           const float *x, const float *weights, float *out) {
    #pragma omp parallel for num_threads(4) schedule(static)
    for (int row = 0; row < batch * rows; ++row) {
        const float *matrix = weights + (row / rows) * width * cols;
        for (int col = 0; col < cols; col += 16) {
            __m512 acc = _mm512_setzero_ps();
            for (int i = 0; i < width; i += 8) {
                acc = accumulate(acc, x + row * width + i, matrix + i * cols + col, cols);
            }
            _mm512_storeu_ps(out + row * cols + col, acc);
        }
    }
}
