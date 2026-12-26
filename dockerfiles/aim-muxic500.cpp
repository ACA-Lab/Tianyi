#include <immintrin.h>

namespace {
using Floats = __m256;
using Ints = __m256i;

Ints exponent(Floats x) {
    return _mm256_srli_epi32(_mm256_castps_si256(x), 23) & _mm256_set1_epi32(255);
}

// The TF32 dot product aligns four products and the accumulator to one exponent.
// Truncate the partial sum to 24 significant bits before the next group.
Floats accumulate(Floats sum, const Floats *x, const float *weights, int stride) {
    Floats products[4];
    Ints largest = _mm256_max_epi32(exponent(sum), _mm256_set1_epi32(80));
    for (int i = 0; i < 4; ++i) {
        Floats w = _mm256_loadu_ps(weights + i * stride);
        products[i] = x[i] * w;
        Ints power = _mm256_sub_epi32(_mm256_add_epi32(exponent(x[i]), exponent(w)), _mm256_set1_epi32(127));
        largest = _mm256_max_epi32(largest, power);
    }
    Floats scale = _mm256_castsi256_ps(_mm256_slli_epi32(_mm256_sub_epi32(_mm256_set1_epi32(278), largest), 23));
    Floats unit = _mm256_castsi256_ps(_mm256_slli_epi32(_mm256_sub_epi32(largest, _mm256_set1_epi32(24)), 23));
    Ints value = _mm256_cvttps_epi32(sum * scale);
    for (Floats product : products)
        value = _mm256_add_epi32(value, _mm256_cvttps_epi32(product * scale));
    Ints magnitude = _mm256_abs_epi32(value);
    Ints shift = _mm256_setzero_si256();
    for (int bit = 24; bit < 28; ++bit)
        shift = _mm256_sub_epi32(shift, _mm256_cmpgt_epi32(magnitude, _mm256_set1_epi32((1 << bit) - 1)));
    magnitude = _mm256_sllv_epi32(_mm256_srlv_epi32(magnitude, shift), shift);
    return _mm256_cvtepi32_ps(_mm256_sign_epi32(magnitude, value)) * unit;
}
}

extern "C" void convolve(const float *x, const float *weights, float *out,
                         int rows, int channels, int depth) {
    #pragma omp parallel for schedule(static)
    for (int row = 0; row < rows; ++row) {
        for (int col = 0; col < channels; col += 32) {
            Floats sums[4] = {};
            for (int k = 0; k < depth; k += 4) {
                Floats input[4];
                for (int i = 0; i < 4; ++i)
                    input[i] = _mm256_set1_ps(x[row * depth + k + i]);
                for (int i = 0; i < 4; ++i)
                    sums[i] = accumulate(sums[i], input, weights + k * channels + col + i * 8, channels);
            }
            for (int i = 0; i < 4; ++i)
                _mm256_storeu_ps(out + row * channels + col + i * 8, sums[i]);
        }
    }
}
