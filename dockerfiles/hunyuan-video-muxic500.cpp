#include <immintrin.h>

static inline __m512 power_of_two(__m512 value) {
    auto bits = _mm512_and_si512(_mm512_castps_si512(value), _mm512_set1_epi32(0x7f800000));
    return _mm512_castsi512_ps(bits);
}

// A 2 x 2 patch contains 64 BF16 values. Accumulate eight products at a time
// with the same shared exponent and truncation as the C500 projection.
template<int width, int channels>
static void multiply(const float* patches, const float* weights, float* output, int rows) {
    const auto one = _mm512_set1_ps(1.0f);
    #pragma omp parallel for num_threads(4) schedule(static)
    for (int row = 0; row < rows; ++row) {
        for (int col = 0; col < channels; col += 16) {
            auto acc = _mm512_setzero_ps();
            for (int k = 0; k < width; k += 8) {
                __m512 products[8];
                auto peak = _mm512_max_ps(_mm512_abs_ps(acc), _mm512_set1_ps(0x1p-80f));
                for (int i = 0; i < 8; ++i) {
                    auto x = _mm512_set1_ps(patches[row * width + k + i]);
                    auto w = _mm512_loadu_ps(weights + (k + i) * channels + col);
                    products[i] = _mm512_mul_ps(x, w);
                    auto magnitude = _mm512_mul_ps(power_of_two(x), power_of_two(w));
                    peak = _mm512_max_ps(peak, magnitude);
                }
                auto exponent = _mm512_sub_ps(_mm512_getexp_ps(peak), _mm512_set1_ps(24.0f));
                auto unit = _mm512_scalef_ps(one, exponent);
                auto scale = _mm512_div_ps(one, unit);
                auto sum = _mm512_cvttps_epi32(_mm512_mul_ps(acc, scale));
                for (auto product : products) {
                    auto term = _mm512_cvttps_epi32(_mm512_mul_ps(product, scale));
                    sum = _mm512_add_epi32(sum, term);
                }
                auto rounded = _mm512_cvt_roundepi32_ps(sum, _MM_FROUND_TO_ZERO | _MM_FROUND_NO_EXC);
                acc = _mm512_mul_ps(rounded, unit);
            }
            _mm512_storeu_ps(output + row * channels + col, acc);
        }
    }
}

extern "C" void project(const float* patches, const float* weights, float* output, int rows) {
    multiply<64, 512>(patches, weights, output, rows);
}

extern "C" void project_time(const float* x, const float* weights, float* output, int rows, int width) {
    if (width == 64) {
        multiply<64, 3072>(x, weights, output, rows);
    } else {
        multiply<1536, 3072>(x, weights, output, rows);
    }
}

extern "C" void project_dancer(const float* x, const float* weights, float* output, int rows, int width) {
    // 16, 36 and 68 input channels per pixel, packed into four-pixel patches.
    if (width == 64) {
        multiply<64, 5120>(x, weights, output, rows);
    } else if (width == 256) {
        multiply<256, 5120>(x, weights, output, rows);
    } else {
        multiply<384, 5120>(x, weights, output, rows);
    }
}

extern "C" bool project_ltx(const float* x, const float* weights, float* output,
                            int rows, int width, int channels) {
    if (width == 128 && channels == 4096) {
        multiply<128, 4096>(x, weights, output, rows);
    } else if (width == 4096 && channels == 4096) {
        multiply<4096, 4096>(x, weights, output, rows);
    } else if (width == 4096 && channels == 10240) {
        multiply<4096, 10240>(x, weights, output, rows);
    } else if (width == 10240 && channels == 4096) {
        multiply<10240, 4096>(x, weights, output, rows);
    } else {
        return false;
    }
    return true;
}
