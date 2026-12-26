#include <math.h>
#include <stdint.h>

// Each channel takes the first normal from its own Philox4x32-10 counter.
void bedroom_noise(uint64_t seed, uint32_t draw, float *output) {
    for (uint32_t i = 0; i < 3 * 256 * 256; ++i) {
        uint32_t x = draw, y = 0, z = i, w = 0;
        uint32_t key0 = seed, key1 = seed >> 32;
        for (int round = 0; round < 10; ++round) {
            const uint64_t left = (uint64_t)x * 0xd2511f53u;
            const uint64_t right = (uint64_t)z * 0xcd9e8d57u;
            x = (right >> 32) ^ y ^ key0;
            y = right;
            z = (left >> 32) ^ w ^ key1;
            w = left;
            key0 += 0x9e3779b9u;
            key1 += 0xbb67ae85u;
        }

        // Round after the half-unit offset, before the FP32 Box-Muller transform.
        const float u = ((double)x + 0.5) * 0x1p-32;
        const float angle = ((double)y + 0.5) * 0x1.921fb6p-30;
        output[i] = sqrtf(-2.0f * logf(u)) * sinf(angle);
    }
}
