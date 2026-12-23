#include <algorithm>
#include <cmath>
#include <immintrin.h>

namespace {
using Float8 = __m256;
using Int8 = __m256i;

Int8 exponent(Float8 x) {
    return _mm256_and_si256(_mm256_castps_si256(x), _mm256_set1_epi32(0x7f800000));
}

// The reference projects one RGB pixel at a time, padded to eight BF16 lanes.
// Accumulate each group at a common exponent before rounding towards zero.
Float8 accumulate(Float8 acc, const float *pixel, const float *weight, int width) {
    Float8 products[8];
    Int8 largest = _mm256_max_epi32(exponent(acc), _mm256_set1_epi32(47 << 23));
    for (int k = 0; k < 8; ++k) {
        Float8 a = _mm256_set1_ps(pixel[k]);
        Float8 b = _mm256_loadu_ps(weight + k * width);
        products[k] = _mm256_mul_ps(a, b);
        Float8 scale = _mm256_mul_ps(_mm256_castsi256_ps(exponent(a)),
                                    _mm256_castsi256_ps(exponent(b)));
        largest = _mm256_max_epi32(largest, exponent(scale));
    }

    // A float has 24 significand bits and a biased exponent (127).
    const Int8 bias = _mm256_set1_epi32(int((2 * 127u + 24) << 23));
    Float8 scale = _mm256_castsi256_ps(_mm256_sub_epi32(bias, largest));
    Int8 sum = _mm256_cvttps_epi32(_mm256_mul_ps(acc, scale));
    for (Float8 value : products) {
        sum = _mm256_add_epi32(sum, _mm256_cvttps_epi32(_mm256_mul_ps(value, scale)));
    }
    Int8 inverse = _mm256_sub_epi32(largest, _mm256_set1_epi32(24 << 23));
    return _mm256_mul_ps(_mm256_cvtepi32_ps(sum), _mm256_castsi256_ps(inverse));
}

constexpr float a = -0.75f;

float inner(float x) {
    return std::fma(std::fma(a + 2, x, -(a + 3)) * x, x, 1.f);
}

float outer(float x) {
    return std::fma(std::fma(std::fma(a, x, -5 * a), x, 8 * a), x, -4 * a);
}

struct Cubic {
    int index[4];
    float weights[4];

    Cubic(int position, int size, float scale) {
        float x = std::fma(scale, position + 0.5f, -0.5f);
        int left = std::floor(x);
        float t = x - left;
        weights[0] = outer(t + 1);
        weights[1] = inner(t);
        weights[2] = inner(1 - t);
        weights[3] = outer(2 - t);
        for (int j = 0; j < 4; ++j) {
            index[j] = std::clamp(left + j - 1, 0, size - 1);
        }
    }

    float interpolate(const float *v) const {
        float s = std::fma(v[0], weights[0], v[1] * weights[1]);
        return std::fma(v[3], weights[3], std::fma(v[2], weights[2], s));
    }
};
}  // namespace

extern "C" void project(int depth, int width, int rows, const float *input,
                        const float *weight, float *output) {
#pragma omp parallel num_threads(4)
    {
        unsigned previous = _mm_getcsr();
        _MM_SET_ROUNDING_MODE(_MM_ROUND_TOWARD_ZERO);
#pragma omp for
        for (int i = 0; i < rows; ++i) {
            for (int c = 0; c < width; c += 8) {
                Float8 acc = _mm256_setzero_ps();
                for (int j = 0; j < depth; j += 8) {
                    acc = accumulate(acc, input + i * depth + j, weight + j * width + c, width);
                }
                _mm256_storeu_ps(output + i * width + c, acc);
            }
        }
        _mm_setcsr(previous);
    }
}

extern "C" void resize(const float *input, float *output, int size, int target,
                       int channels, float scale) {
#pragma omp parallel for num_threads(4)
    for (int i = 0; i < target * target; ++i) {
        Cubic row(i / target, size, scale);
        Cubic col(i % target, size, scale);
        for (int k = 0; k < channels; ++k) {
            float vertical[4];
            for (int r = 0; r < 4; ++r) {
                float horizontal[4];
                for (int j = 0; j < 4; ++j) {
                    int p = row.index[r] * size + col.index[j];
                    horizontal[j] = input[p * channels + k];
                }
                vertical[r] = col.interpolate(horizontal);
            }
            output[i * channels + k] = row.interpolate(vertical);
        }
    }
}
