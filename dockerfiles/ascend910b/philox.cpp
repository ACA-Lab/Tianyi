#include <cmath>
#include <cstdint>

// One Philox subsequence per pixel, one four-word draw per scheduler step.
extern "C" void noise(float *output, uint64_t seed, int start, int draws,
                      int batch, int elements) {
#pragma omp parallel for num_threads(4) if(draws * batch > 16)
    for (int row = 0; row < draws * batch; ++row) {
        const uint64_t sample = seed + row % batch;
        for (int i = 0; i < elements; ++i) {
            uint32_t x = start + row / batch, y = 0, z = i, w = 0;
            uint32_t low = sample, high = sample >> 32;
            for (int round = 0; round < 10; ++round) {
                const uint64_t a = 0xD2511F53ULL * x;
                const uint64_t b = 0xCD9E8D57ULL * z;
                x = (b >> 32) ^ y ^ low;
                y = b;
                z = (a >> 32) ^ w ^ high;
                w = a;
                low += 0x9E3779B9;
                high += 0xBB67AE85;
            }
            const float u = x * 0x1p-32f + 0x1p-33f;
            const float angle = y * (0x1p-32f * 6.2831855f) + 0x1p-33f * 6.2831855f;
            output[row * elements + i] = std::sqrt(-2.f * std::log(u)) * std::sin(angle);
        }
    }
}
