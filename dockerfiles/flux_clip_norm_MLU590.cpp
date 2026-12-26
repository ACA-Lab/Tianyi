#include <cmath>

namespace {
constexpr int width = 768;

struct Moments {
    float mean = 0;
    float m2 = 0;
    float count = 0;

    void add(float value) {
        float delta = value - mean;
        count += 1;
        mean = std::fma(delta, 1.0f / count, mean);
        m2 = std::fma(delta, value - mean, m2);
    }

    void merge(const Moments& other) {
        float delta = other.mean - mean;
        float total = count + other.count;
        float right = other.count / total;
        m2 = std::fma(delta * delta * count, right, m2 + other.m2);
        mean = std::fma(right, other.mean, mean * (count / total));
        count = total;
    }
};

// The cached A100 values cover [1, 4). Scale by an even power of two.
float inverse_sqrt(float value, const float* table) {
    int exponent = std::ilogb(value);
    if (exponent % 2)
        --exponent;
    constexpr int range = 1 << 23;
    int index = int((std::ldexp(value, -exponent) - 1) * range);
    if (index >= range)
        index = range + (index - range) / 2;
    return std::ldexp(table[index], -exponent / 2);
}
}  // namespace

extern "C" void clip_norm(const float* input, const float* weight, const float* bias,
                          const float* table, float* output, int rows) {
    for (int row = 0; row < rows; ++row) {
        Moments lanes[128];
        for (int i = 0; i < width; ++i)
            lanes[(i / 4) % 128].add(input[i]);
        // Preserve the reduction order of four 32-lane warps.
        for (int warp = 0; warp < 128; warp += 32)
            for (int offset = 16; offset; offset /= 2)
                for (int i = 0; i < offset; ++i)
                    lanes[warp + i].merge(lanes[warp + i + offset]);
        lanes[0].merge(lanes[64]);
        lanes[32].merge(lanes[96]);
        lanes[0].merge(lanes[32]);
        float scale = inverse_sqrt(lanes[0].m2 / width + 1.e-5f, table);
        for (int i = 0; i < width; ++i)
            output[i] = std::fma((input[i] - lanes[0].mean) * scale, weight[i], bias[i]);
        input += width;
        output += width;
    }
}
