// Emulate the A100 accumulation order for the Canny v2 image and hint projections.
#include <cmath>
#include <cstdint>
#include <cstring>
#include <immintrin.h>

static __m512 exponent(__m512 x) {
    return _mm512_castsi512_ps(_mm512_and_si512(
        _mm512_castps_si512(x), _mm512_set1_epi32(0x7f800000)));
}

// Align eight BF16 products and the previous sum to one exponent before addition.
extern "C" void project(int rows, int depth, int cols, const float* x,
                        const float* weight, float* output) {
    #pragma omp parallel for num_threads(4) schedule(static)
    for (int row = 0; row < rows; ++row) {
        for (int col = 0; col < cols; col += 16) {
            __m512 sum = _mm512_setzero_ps();
            for (int i = 0; i < depth; i += 8) {
                __m512 products[8];
                __m512 largest = _mm512_max_ps(_mm512_abs_ps(sum), _mm512_set1_ps(0x1p-80f));
                for (int j = 0; j < 8; ++j) {
                    auto a = _mm512_set1_ps(x[row * depth + i + j]);
                    auto b = _mm512_loadu_ps(weight + (i + j) * cols + col);
                    products[j] = _mm512_mul_ps(a, b);
                    largest = _mm512_max_ps(largest, _mm512_mul_ps(exponent(a), exponent(b)));
                }
                auto power = _mm512_castps_si512(exponent(largest));
                auto scale = _mm512_castsi512_ps(_mm512_sub_epi32(
                    _mm512_set1_epi32((254u + 24) << 23), power));
                auto step = _mm512_castsi512_ps(_mm512_sub_epi32(power, _mm512_set1_epi32(24 << 23)));
                auto units = _mm512_cvttps_epi32(_mm512_mul_ps(sum, scale));
                for (auto product : products) {
                    units = _mm512_add_epi32(units, _mm512_cvttps_epi32(_mm512_mul_ps(product, scale)));
                }
                sum = _mm512_mul_ps(step, _mm512_cvt_roundepi32_ps(
                    units, _MM_FROUND_TO_ZERO | _MM_FROUND_NO_EXC));
            }
            _mm512_storeu_ps(output + row * cols + col, _mm512_add_ps(sum, _mm512_setzero_ps()));
        }
    }
}

struct Moments {
    float mean{}, m2{}, count{};

    void add(float value) {
        float delta = value - mean;
        count += 1;
        mean = std::fma(delta, 1.0f / count, mean);
        m2 = std::fma(delta, value - mean, m2);
    }

    void merge(Moments other) {
        float inverse = 1.0f / (count + other.count);
        float ratio = other.count * inverse;
        float delta = other.mean - mean;
        m2 = (m2 + other.m2) + (delta * delta * count) * ratio;
        mean = std::fma(ratio, other.mean, mean * (count * inverse));
        count += other.count;
    }
};

// The first double block normalizes 3072 channels without affine parameters.
extern "C" void normalize(int rows, const float* x, float* out, const int8_t* offsets) {
    for (int i = 0; i < rows; ++i, x += 3072, out += 3072) {
        Moments lanes[128]{};
        for (int j = 0; j < 3072; ++j)
            lanes[j / 4 % 128].add(x[j]);
        for (int warp = 0; warp < 128; warp += 32)
            for (int stride = 16; stride > 0; stride /= 2)
                for (int j = 0; j < stride; ++j)
                    lanes[warp + j].merge(lanes[warp + j + stride]);
        lanes[0].merge(lanes[64]);
        lanes[32].merge(lanes[96]);
        lanes[0].merge(lanes[32]);
        float variance = lanes[0].m2 / 3072 + 1e-6f;
        float inverse = static_cast<float>(1.0 / std::sqrt(static_cast<double>(variance)));
        int32_t bits, rounded;
        std::memcpy(&bits, &variance, sizeof(bits));
        std::memcpy(&rounded, &inverse, sizeof(rounded));
        rounded += offsets[(bits - (127 << 23)) & 0xffffff];
        std::memcpy(&inverse, &rounded, sizeof(inverse));
        for (int j = 0; j < 3072; ++j)
            out[j] = std::fma((x[j] - lanes[0].mean) * inverse, 1.0f, 0.0f);
    }
}
