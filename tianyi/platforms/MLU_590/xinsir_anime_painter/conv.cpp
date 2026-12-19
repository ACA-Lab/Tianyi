// Match the FP16 accumulation order in the last Anime Painter control projection.
#include <algorithm>
#include <array>
#include <cstdint>
#include <cstdlib>
#include <map>

namespace {
using Half = uint16_t;
using Int = int64_t;
constexpr int channels = 256;
constexpr int outputs = 320;
using Patch = std::array<Half, channels * 9>;
using Pixel = std::array<Int, outputs>;

// Every finite half is an integer multiple of 2^-24.
Int units(Half h) {
    int exponent = (h >> 10) & 31;
    Int mantissa = h & 1023;
    if (exponent) mantissa = (1024 + mantissa) << (exponent - 1);
    return h >> 15 ? -mantissa : mantissa;
}

int bits(Int magnitude) {
    return magnitude ? 64 - __builtin_clzll(magnitude) : 0;
}

Int truncate_bits(Int x, int shift) {
    Int magnitude = (std::abs(x) >> shift) << shift;
    return x < 0 ? -magnitude : magnitude;
}

// Products have scale 2^-48. Round to the nearest half, with ties to even.
Int round_half(Int x) {
    Int magnitude = std::abs(x);
    int shift = std::max(24, bits(magnitude) - 11);
    Int high = magnitude >> shift;
    Int remainder = magnitude - (high << shift);
    Int midpoint = Int{1} << (shift - 1);
    if (remainder > midpoint || (remainder == midpoint && (high & 1))) ++high;
    return x < 0 ? -(high << shift) : high << shift;
}

Int project(const Patch& patch, const Half* kernel, Half bias) {
    Int sum = 0;
    for (int c = 0; c < channels; c += 8) {
        for (int offset = 0; offset < 9; ++offset) {
            std::array<Int, 8> products;
            Int peak = std::abs(sum);
            for (int i = 0; i < 8; ++i) {
                int k = (c + i) * 9 + offset;
                products[i] = units(patch[k]) * units(kernel[k]);
                peak = std::max(peak, std::abs(products[i]));
            }
            // Eight channels share an exponent. Keep two guard bits until the sum.
            int shift = std::max(0, bits(peak) - 26);
            sum = truncate_bits(sum, shift);
            for (Int value : products) sum += truncate_bits(value, shift);
            sum = truncate_bits(sum, std::max(0, bits(std::abs(sum)) - 24));
        }
    }
    constexpr Int scale = Int{1} << 24;
    return round_half(round_half(sum) + units(bias) * scale) / scale;
}
}  // namespace

extern "C" void project_control(const Half* input, const Half* weight, const Half* bias,
                                Int* output, int batch, int height, int width) {
    // The neutral GenEval control map repeats most 3x3 patches.
    std::map<Patch, Pixel> cache;
    for (int n = 0; n < batch; ++n) {
        for (int y = 0; y < height; ++y) {
            for (int x = 0; x < width; ++x) {
                Patch patch{};
                for (int c = 0; c < channels; ++c) {
                    for (int k = 0; k < 9; ++k) {
                        int row = y + k / 3 - 1, col = x + k % 3 - 1;
                        if (row >= 0 && row < height && col >= 0 && col < width)
                            patch[c * 9 + k] = input[((n * channels + c) * height + row) * width + col];
                    }
                }
                auto [it, fresh] = cache.try_emplace(patch);
                for (int o = 0; o < outputs; ++o) {
                    if (fresh) it->second[o] = project(patch, weight + o * patch.size(), bias[o]);
                    output[((n * outputs + o) * height + y) * width + x] = it->second[o];
                }
            }
        }
    }
}
