#include <cstdint>
#include <cstring>

static double from_bf16(uint16_t value) {
    uint32_t bits = uint32_t(value) << 16;
    float result;
    std::memcpy(&result, &bits, sizeof(result));
    return result;
}

static uint16_t to_bf16(double value) {
    // Match Torch's FP64 to FP32 cast followed by round-to-nearest-even.
    float f = static_cast<float>(value);
    uint32_t bits;
    std::memcpy(&bits, &f, sizeof(bits));
    if ((bits & 0x7fffffffU) > 0x7f800000U) return 0xffff;
    return (bits + 0x7fffU + ((bits >> 16) & 1)) >> 16;
}

extern "C" void rotate(const uint16_t *input, const double *freqs, uint16_t *output,
                       int rows, int heads, int width) {
    #pragma omp parallel for schedule(static)
    for (int row = 0; row < rows; ++row) {
        const double *phase = freqs + row * width;
        for (int head = 0; head < heads; ++head) {
            const int start = (row * heads + head) * width;
            #pragma omp simd
            for (int d = 0; d < width; d += 2) {
                double a = from_bf16(input[start + d]);
                double b = from_bf16(input[start + d + 1]);
                double c = phase[d], s = phase[d + 1];
                output[start + d] = to_bf16(a * c - b * s);
                output[start + d + 1] = to_bf16(a * s + b * c);
            }
        }
    }
}
