#include <immintrin.h>

// The patch convolution reduces one RGB pixel at a time. Linear layers
// accumulate eight BF16 products at a shared exponent before rounding.
template <int group>
static void multiply(int inner, int width, int rows, const float *x,
                     const float *weight, float *output) {
#pragma omp parallel num_threads(4)
    {
        const unsigned saved = _mm_getcsr();
        _MM_SET_ROUNDING_MODE(_MM_ROUND_TOWARD_ZERO);
        auto exponent = [](__m256 value) {
            return _mm256_and_si256(_mm256_castps_si256(value), _mm256_set1_epi32(0x7f800000));
        };
#pragma omp for schedule(static)
        for (int row = 0; row < rows; ++row) {
            for (int col = 0; col < width; col += 8) {
                float *dest = output + row * width + col;
                __m256 acc = _mm256_loadu_ps(dest);
                for (int base = 0; base < inner; base += group) {
                    __m256 products[group];
                    __m256i largest = _mm256_max_epi32(exponent(acc), _mm256_set1_epi32(47 << 23));
                    for (int k = 0; k < group; ++k) {
                        const auto a = _mm256_set1_ps(x[row * inner + base + k]);
                        const auto b = _mm256_loadu_ps(weight + (base + k) * width + col);
                        products[k] = _mm256_mul_ps(a, b);
                        const auto scale = _mm256_mul_ps(_mm256_castsi256_ps(exponent(a)),
                                                         _mm256_castsi256_ps(exponent(b)));
                        largest = _mm256_max_epi32(largest, exponent(scale));
                    }
                    // Keep 24 fractional bits relative to the largest exponent.
                    const auto scale = _mm256_castsi256_ps(
                        _mm256_sub_epi32(_mm256_set1_epi32(int(278u << 23)), largest));
                    auto sum = _mm256_cvttps_epi32(_mm256_mul_ps(acc, scale));
                    for (auto product : products) {
                        sum = _mm256_add_epi32(sum, _mm256_cvttps_epi32(_mm256_mul_ps(product, scale)));
                    }
                    const auto unit = _mm256_castsi256_ps(
                        _mm256_sub_epi32(largest, _mm256_set1_epi32(24 << 23)));
                    acc = _mm256_mul_ps(_mm256_cvtepi32_ps(sum), unit);
                }
                _mm256_storeu_ps(dest, acc);
            }
        }
        _mm_setcsr(saved);
    }
}

extern "C" void project(int inner, int width, int rows, const float *x,
                        const float *weight, float *output) {
    if (inner == 1176 && width == 1280) {
        multiply<3>(inner, width, rows, x, weight, output);
    } else {
        multiply<8>(inner, width, rows, x, weight, output);
    }
}
