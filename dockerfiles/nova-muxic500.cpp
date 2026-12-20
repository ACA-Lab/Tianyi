#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <immintrin.h>

static float as_float(uint32_t bits) {
    float value;
    std::memcpy(&value, &bits, sizeof(value));
    return value;
}

static int32_t as_bits(float value) {
    int32_t bits;
    std::memcpy(&bits, &value, sizeof(bits));
    return bits;
}

// Match the A100 log approximation, rounding each multiply-add only once.
static float radius(float u) {
    int32_t exponent = (as_bits(u) - 0x3f2aaaab) & -0x800000;
    float y = as_float(as_bits(u) - exponent) - 1.0f;
    float p = as_float(0xbe055027);
    for (uint32_t term : {0x3e1039f6u, 0xbdf8cdccu, 0x3e0f2955u, 0xbe2ad8b9u,
                          0x3e4ced0bu, 0xbe7fff22u, 0x3eaaaa78u, 0xbf000000u}) {
        p = std::fma(p, y, as_float(term));
    }
    float log_u = std::fma(float(exponent >> 23), as_float(0x3f317218), std::fma(p * y, y, y));
    return std::sqrt(-2.0f * log_u);
}

// Each row is a separate normal draw on the same generator. NOVA's latent
// fits in one CUDA launch, so only the first Box-Muller output is used.
extern "C" void nova_noise(uint64_t seed, uint64_t offset, int rows, int width,
                           const int32_t *angles, const float *values, int entries,
                           const float *dense, uint16_t *out) {
    constexpr int cutoff = (127 - 6) << 23;
    #pragma omp parallel for num_threads(4) schedule(static)
    for (int row = 0; row < rows; ++row) {
        for (int base = 0; base < width; base += 256) {
            float magnitudes[256];
            int32_t phases[256];
            int count = std::min(256, width - base);
            #pragma omp simd
            for (int i = 0; i < count; ++i) {
                uint64_t block = offset / 4 + row;
                uint32_t x = block, y = block >> 32, z = base + i, w = 0;
                uint32_t key0 = seed, key1 = seed >> 32;
                for (int k = 0; k < 10; ++k) {
                    uint64_t left = uint64_t(x) * 0xd2511f53u;
                    uint64_t right = uint64_t(z) * 0xcd9e8d57u;
                    x = (right >> 32) ^ y ^ key0;
                    y = right;
                    z = (left >> 32) ^ w ^ key1;
                    w = left;
                    key0 += 0x9e3779b9u;
                    key1 += 0xbb67ae85u;
                }
                magnitudes[i] = radius(float(x) * 0x1p-32f + 0x1p-33f);
                phases[i] = as_bits(std::fma(float(y), 0x1.921fb6p-30f, 0x1.921fb6p-31f));
            }
            for (int i = 0; i < count; ++i) {
                int32_t phase = phases[i];
                float sine = phase >= cutoff
                    ? dense[phase - cutoff]
                    : values[std::upper_bound(angles, angles + entries, phase) - angles - 1];
                float r = magnitudes[i];
                out[row * width + base + i] = r == 0.0f ? 0 : _cvtss_sh(r * sine, 0);
            }
        }
    }
}
