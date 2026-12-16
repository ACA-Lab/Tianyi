#include <bit>
#include <cmath>
#include <cstdint>

namespace {
constexpr unsigned kFirstAngle = (127 - 32) << 23;
constexpr unsigned kTableSize = 35 << 23;

float radius(uint32_t word) {
    // Follow the FP32 logarithm in a100_noise.radius, including each fused operation.
    const float u = float(word) * 0x1p-32f + 0x1p-33f;
    const uint32_t bits = std::bit_cast<uint32_t>(u);
    const uint32_t exponent = (bits - 1059760811u) & 0xff800000u;
    const float power = static_cast<int32_t>(exponent) >> 23;
    const float y = std::bit_cast<float>(bits - exponent) - 1.0f;
    constexpr uint32_t coefficients[] = {
        0x3e1039f6u, 0xbdf8cdccu, 0x3e0f2955u, 0xbe2ad8b9u,
        0x3e4ced0bu, 0xbe7fff22u, 0x3eaaaa78u, 0xbf000000u,
    };
    float p = std::bit_cast<float>(0xbe055027u);
    for (auto bits : coefficients) p = std::fma(p, y, std::bit_cast<float>(bits));
    const float log_u = std::fma(power, std::bit_cast<float>(0x3f317218u), std::fma(p * y, y, y));
    return std::sqrt(-2.0f * log_u);
}

// Both latent shapes fit in the first A100 normal draw per Philox lane.
template <int kLatentSize>
int fill_noise(uint64_t seed, uint64_t start, int draws, const float* sine, float* output) {
    for (int i = 0; i < draws * kLatentSize; ++i) {
        const uint64_t counter = start + i / kLatentSize;
        uint32_t x = counter, y = counter >> 32, z = i % kLatentSize, w = 0;
        uint32_t key0 = seed, key1 = seed >> 32;
        for (int round = 0; round < 10; ++round) {
            const uint64_t left = uint64_t(x) * 0xd2511f53u;
            const uint64_t right = uint64_t(z) * 0xcd9e8d57u;
            x = (right >> 32) ^ y ^ key0;
            y = right;
            z = (left >> 32) ^ w ^ key1;
            w = left;
            key0 += 0x9e3779b9u;
            key1 += 0xbb67ae85u;
        }
        const float angle = std::fma(float(y), 0x1.921fb6p-30f, 0x1.921fb6p-31f);
        const uint32_t index = std::bit_cast<uint32_t>(angle) - kFirstAngle;
        if (index >= kTableSize) return 1;
        output[i] = radius(x) * sine[index];
    }
    return 0;
}
}  // namespace

extern "C" int nova_noise(uint64_t seed, uint64_t start, int draws, const float* sine, float* output) {
    return fill_noise<4 * 60 * 96>(seed, start, draws, sine, output);
}

extern "C" int ddpm128_noise(uint64_t seed, uint64_t start, int draws, const float* sine, float* output) {
    return fill_noise<3 * 128 * 128>(seed, start, draws, sine, output);
}
