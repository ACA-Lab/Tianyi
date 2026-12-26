#include <algorithm>
#include <immintrin.h>

// Resident layers accumulate FP32 products in rank order, without FMA.
extern "C" void resident(const float* up, const float* down, float* out,
                         int rows, int cols, int rank) {
#pragma omp parallel for num_threads(4) schedule(static)
    for (int i = 0; i < rows; i += 8) {
        for (int j = 0; j < cols; j += 128) {
            int end = std::min(j + 128, cols);
            for (int k = 0; k < rank; ++k) {
                for (int row = i; row < std::min(i + 8, rows); ++row) {
                    float scale = up[row * rank + k];
#pragma omp simd
                    for (int col = j; col < end; ++col)
                        out[row * cols + col] += scale * down[k * cols + col];
                }
            }
        }
    }
}

static inline __m256i exponent(__m256 x) {
    return _mm256_and_si256(_mm256_srli_epi32(_mm256_castps_si256(x), 23),
                            _mm256_set1_epi32(255));
}

static inline __m256 power_of_two(__m256i biased) {
    return _mm256_castsi256_ps(_mm256_slli_epi32(biased, 23));
}

// For BF16 updates, truncate eight products and the running sum to a
// shared binary scale before each addition. Each lane holds one column.
extern "C" void offloaded(const float* up, const float* down, float* out,
                          int rows, int cols, int rank) {
#pragma omp parallel num_threads(4)
    {
        unsigned saved = _mm_getcsr();
        _MM_SET_ROUNDING_MODE(_MM_ROUND_TOWARD_ZERO);
#pragma omp for schedule(static)
        for (int i = 0; i < rows; ++i) {
            for (int j = 0; j < cols; j += 8) {
                __m256 acc = _mm256_setzero_ps();
                for (int k = 0; k < rank; k += 8) {
                    __m256 products[8];
                    auto peak = _mm256_max_epi32(exponent(acc), _mm256_set1_epi32(28));
                    for (int t = 0; t < 8; ++t) {
                        auto a = _mm256_set1_ps(up[i * rank + k + t]);
                        auto b = _mm256_loadu_ps(down + (k + t) * cols + j);
                        products[t] = _mm256_mul_ps(a, b);
                        auto sum = _mm256_add_epi32(exponent(a), exponent(b));
                        peak = _mm256_max_epi32(peak, _mm256_sub_epi32(sum, _mm256_set1_epi32(127)));
                    }
                    // The reciprocal exponent uses 2 * 127 + 24.
                    auto unit = power_of_two(_mm256_sub_epi32(peak, _mm256_set1_epi32(24)));
                    auto inv = power_of_two(_mm256_sub_epi32(_mm256_set1_epi32(278), peak));
                    auto total = _mm256_cvttps_epi32(_mm256_mul_ps(acc, inv));
                    for (auto p : products)
                        total = _mm256_add_epi32(total, _mm256_cvttps_epi32(_mm256_mul_ps(p, inv)));
                    acc = _mm256_mul_ps(_mm256_cvtepi32_ps(total), unit);
                }
                _mm256_storeu_ps(out + i * cols + j, acc);
            }
        }
        _mm_setcsr(saved);
    }
}
