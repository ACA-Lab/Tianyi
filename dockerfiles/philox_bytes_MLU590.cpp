#include <algorithm>
#include <cstdint>

// Match the low byte of each torch.randint lane on an A100 with 108 SMs.
extern "C" void philox_bytes(uint8_t* output, uint64_t count, uint64_t seed) {
    const auto stride = std::min<uint64_t>((count + 255) / 256 * 256, 108 * 2048);
    const auto blocks = (count + 4 * stride - 1) / (4 * stride);
#pragma omp parallel for schedule(static)
    for (uint64_t block = 0; block < blocks; ++block) {
        for (uint32_t thread = 0; thread < stride; ++thread) {
            uint32_t x = block, y = 0, z = thread, w = 0;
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
            uint64_t index = block * 4 * stride + thread;
            for (auto word : {x, y, z, w}) {
                if (index < count) output[index] = static_cast<uint8_t>(word);
                index += stride;
            }
        }
    }
}
