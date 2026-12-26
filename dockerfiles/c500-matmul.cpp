#include <immintrin.h>
#include <cmath>

static inline __m512i exponent(__m512 value) {
    return _mm512_and_si512(_mm512_castps_si512(value), _mm512_set1_epi32(0x7f800000));
}

// Accumulate a group of products at a common exponent. Truncate before summing
// and again when converting the integer sum back to float.
template <int group, int min_exp, bool product_exp>
static inline __m512 accumulate(__m512 acc, const float *x, const float *w, int stride) {
    __m512 products[group];
    __m512 peak = _mm512_abs_ps(acc);
    for (int i = 0; i < group; ++i) {
        __m512 a = _mm512_set1_ps(x[i]);
        __m512 b = _mm512_loadu_ps(w + i * stride);
        products[i] = _mm512_mul_ps(b, a);
        __m512 base = _mm512_mul_ps(_mm512_castsi512_ps(exponent(b)),
                                    _mm512_castsi512_ps(exponent(a)));
        peak = _mm512_max_ps(peak, product_exp ? _mm512_abs_ps(products[i]) : base);
    }
    __m512i exp = exponent(_mm512_max_ps(peak, _mm512_set1_ps(std::ldexp(1.0f, min_exp))));
    __m512 scale = _mm512_castsi512_ps(_mm512_sub_epi32(_mm512_set1_epi32(278u << 23), exp));
    __m512 step = _mm512_castsi512_ps(_mm512_sub_epi32(exp, _mm512_set1_epi32(24 << 23)));
    __m512i sum = _mm512_cvttps_epi32(_mm512_mul_ps(acc, scale));
    for (auto product : products) {
        sum = _mm512_add_epi32(sum, _mm512_cvttps_epi32(_mm512_mul_ps(product, scale)));
    }
    return _mm512_mul_ps(_mm512_cvt_roundepi32_ps(sum, _MM_FROUND_TO_ZERO | _MM_FROUND_NO_EXC), step);
}

template <int group, int min_exp, bool product_exp = false, bool carry = false>
static void multiply(int batch, int rows, int width, int cols,
                           const float *x, const float *weights, float *out) {
    #pragma omp parallel for num_threads(4) schedule(static)
    for (int row = 0; row < batch * rows; ++row) {
        const float *matrix = weights + (row / rows) * width * cols;
        for (int col = 0; col < cols; col += 16) {
            __m512 acc = carry ? _mm512_loadu_ps(out + row * cols + col) : _mm512_setzero_ps();
            for (int i = 0; i < width; i += group) {
                acc = accumulate<group, min_exp, product_exp>(
                    acc, x + row * width + i, matrix + i * cols + col, cols);
            }
            _mm512_storeu_ps(out + row * cols + col, acc);
        }
    }
}

extern "C" void batched_mm(int batch, int rows, int width, int cols,
                           const float *x, const float *weights, float *out) {
    multiply<8, -80>(batch, rows, width, cols, x, weights, out);
}

// Attention carries the weighted values across 64-key tiles.
extern "C" void accumulate_mm(int batch, int rows, int width, int cols,
                              const float *x, const float *weights, float *out) {
    multiply<8, -80, false, true>(batch, rows, width, cols, x, weights, out);
}

// R3GAN uses different accumulator exponent floors in the initial TF32
// convolutions and the later BF16 residual blocks.
extern "C" void tf32_mm(int batch, int rows, int width, int cols,
                        const float *x, const float *weights, float *out) {
    multiply<4, -47>(batch, rows, width, cols, x, weights, out);
}

extern "C" void bf16_mm(int batch, int rows, int width, int cols,
                        const float *x, const float *weights, float *out) {
    multiply<8, -67>(batch, rows, width, cols, x, weights, out);
}

extern "C" void projection_mm(int batch, int rows, int width, int cols,
                              const float *x, const float *weights, float *out) {
    multiply<8, -80, true>(batch, rows, width, cols, x, weights, out);
}

extern "C" void basis_mv(int rows, int width, const float *x, const float *weight, float *out) {
    for (int i = 0; i < rows; ++i) {
        float sums[16] = {};
        for (int j = 0; j < width; ++j) {
            int lane = j % 16;
            sums[lane] = std::fma(weight[i * width + j], x[j], sums[lane]);
        }
        for (int j = 1; j < 16; ++j) sums[0] += sums[j];
        out[i] = sums[0];
    }
}

// Wan-Alpha reuses each 16-column tile for all tokens in a text projection.
extern "C" void packed_mm(int batch, int rows, int width, int cols,
                          const float *x, const float *tiles, float *out) {
    #pragma omp parallel for collapse(2) num_threads(12) schedule(static)
    for (int b = 0; b < batch; ++b) {
        for (int col = 0; col < cols; col += 16) {
            const float *tile = tiles + (b * cols + col) * width;
            for (int i = 0; i < rows; ++i) {
                int row = b * rows + i;
                __m512 acc = _mm512_setzero_ps();
                for (int k = 0; k < width; k += 8) {
                    acc = accumulate<8, -99, false>(acc, x + row * width + k, tile + k * 16, 16);
                }
                _mm512_storeu_ps(out + row * cols + col, acc);
            }
        }
    }
}
