#include <algorithm>
#include <cstdint>

// PyTorch 2.6 Dropout.cu stores four FP32 decisions per A100 thread.
// The next grid pass advances that thread's Philox counter by one.
extern "C" void dropout(uint8_t *mask, uint64_t seed, uint32_t counter, int size) {
    constexpr int threads = 108 * 2048;
    for (int base = 0; base < size / 4; base += threads, ++counter) {
        const int active = std::min(threads, size / 4 - base);
#pragma omp parallel for simd num_threads(2) if(active >= 65536)
        for (int i = 0; i < active; ++i) {
            uint32_t x = counter, y = 0, z = i, w = 0;
            uint32_t low = seed, high = seed >> 32;
#pragma GCC unroll 10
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
            auto keep = [](uint32_t r) { return r * 0x1p-32f + 0x1p-33f < 0.95f; };
            auto dest = mask + 4 * (base + i);
            dest[0] = keep(x);
            dest[1] = keep(y);
            dest[2] = keep(z);
            dest[3] = keep(w);
        }
    }
}
