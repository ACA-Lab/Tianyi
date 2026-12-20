#include <cmath>
#include <cstdint>
#include <cstring>
#include <initializer_list>

// The first Wan block normalizes 5120 channels. Each lane processes ten
// groups of four values before the warp and block reductions.
static void normalize(const uint16_t *input, float *stats, const int8_t *correction) {
    float mean[128] = {}, m2[128] = {};
    for (int lane = 0; lane < 128; ++lane) {
        int count = 0;
        for (int j = lane * 4; j < 5120; j += 512) {
            for (int k = j; k < j + 4; ++k) {
                uint32_t bits = uint32_t(input[k]) << 16;
                float x;
                std::memcpy(&x, &bits, sizeof(x));
                float delta = x - mean[lane];
                mean[lane] = std::fma(delta, 1.0f / ++count, mean[lane]);
                m2[lane] = std::fma(delta, x - mean[lane], m2[lane]);
            }
        }
    }

    float count = 40.0f;
    for (int offset : {16, 8, 4, 2, 1, 64, 32}) {
        int stride = offset < 32 ? 1 : 32;
        for (int i = 0; i < 128; i += stride) {
            if (offset < 32 ? i % 32 >= offset : i >= offset) continue;
            int j = i + offset;
            float delta = mean[j] - mean[i];
            mean[i] = 0.5f * (mean[i] + mean[j]);
            m2[i] = m2[i] + m2[j] + delta * delta * (count * 0.5f);
        }
        count *= 2;
    }

    float variance = m2[0] / 5120.0f + 1.e-6f;
    float inverse = float(1.0 / std::sqrt(double(variance)));
    uint32_t bits, rounded;
    std::memcpy(&bits, &variance, sizeof(bits));
    std::memcpy(&rounded, &inverse, sizeof(rounded));
    // The A100 reciprocal square root correction repeats every two exponents.
    rounded += correction[(bits - (127u << 23)) & 0xffffff];
    stats[0] = mean[0];
    std::memcpy(stats + 1, &rounded, sizeof(rounded));
}

extern "C" void layer_stats(int rows, const uint16_t *input, float *stats, const int8_t *correction) {
    #pragma omp parallel for num_threads(4)
    for (int row = 0; row < rows; ++row) {
        normalize(input + row * 5120, stats + row * 2, correction);
    }
}
