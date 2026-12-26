#include <algorithm>
#include <cmath>
#include <cstring>

// The Wan patch convolution flattens a 1 x 2 x 2 patch with 16 channels.
// Accumulate eight BF16 products at a shared exponent with one guard bit.
extern "C" void project(const float *patches, const float *weights, float *out,
                        int rows, int columns) {
#pragma omp parallel for num_threads(4)
    for (int row = 0; row < rows; ++row) {
        float *dst = out + row * columns;
        std::fill_n(dst, columns, 0.0f);
        for (int k = 0; k < 64; k += 8) {
#pragma omp simd
            for (int j = 0; j < columns; ++j) {
                float products[8];
                float largest = std::abs(dst[j]);
                for (int i = 0; i < 8; ++i) {
                    products[i] = patches[row * 64 + k + i] * weights[(k + i) * columns + j];
                    largest = std::max(largest, std::abs(products[i]));
                }
                int bits;
                std::memcpy(&bits, &largest, sizeof(bits));
                int exponent = std::max(bits >> 23, 80);
                int scale = (exponent - 24) << 23;
                float step;
                std::memcpy(&step, &scale, sizeof(step));
                int sum = static_cast<int>(dst[j] / step);
                for (float product : products)
                    sum += static_cast<int>(product / step);

                // Truncate to 24 significant bits before the next group.
                int magnitude = std::abs(sum);
                int shift = 0;
                while ((magnitude >> shift) >= (1 << 24))
                    ++shift;
                magnitude = (magnitude >> shift) << shift;
                dst[j] = static_cast<float>(sum < 0 ? -magnitude : magnitude) * step;
            }
        }
    }
}
