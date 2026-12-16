#include <cstddef>
#include <cstdint>

// PyTorch on A100 assigns four draws to each of 108 x 2048 threads.
extern "C" void philox_bytes(uint8_t *output, size_t size, uint32_t seed) {
    constexpr size_t threads = 108 * 2048;
    for (size_t start = 0; start < size; start += 4 * threads) {
        const uint32_t block = start / (4 * threads);
        for (size_t lane = 0; lane < threads; ++lane) {
            uint32_t x = block, y = 0, z = lane, w = 0;
            uint32_t key0 = seed, key1 = 0;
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
            size_t index = start + lane;
            const uint32_t words[] = {x, y, z, w};
            for (uint32_t word : words) {
                if (index < size) output[index] = word;
                index += threads;
            }
        }
    }
}
