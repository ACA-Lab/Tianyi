#include <algorithm>
#include <cmath>
#include <vector>

namespace {
struct Filter {
    int first;
    std::vector<float> weights;
};

// Match the fused FP32 coordinate and coefficient calculations in CUDA bicubic AA.
Filter make_filter(int index, int width, float scale) {
    const float center = scale * (index + 0.5f);
    const int first = std::max(int(center - 2 * scale + 0.5f), 0);
    const int end = std::min(int(center + 2 * scale + 0.5f), width);
    const float origin = std::fma(-scale, index + 0.5f, float(first));
    Filter filter{first, {}};
    float total = 0;
    for (int i = 0; i < end - first; ++i) {
        float x = std::abs((i + origin + 0.5f) * (1.f / scale));
        float weight = 0;
        if (x < 1)
            weight = std::fma(std::fma(1.5f, x, -2.5f) * x, x, 1.f);
        else if (x < 2)
            weight = -0.5f * std::fma(std::fma(x - 5, x, 8.f), x, -4.f);
        filter.weights.push_back(weight);
        total += weight;
    }
    for (float &weight : filter.weights)
        weight /= total;
    return filter;
}

float sample(const float *row, const Filter &filter, int stride) {
    float sum = 0;
    row += filter.first * stride;
    for (size_t i = 0; i < filter.weights.size(); ++i)
        sum = std::fma(row[i * stride], filter.weights[i], sum);
    return sum;
}
}

extern "C" void resize_square(const float *input, float *output, int width, int size) {
    std::vector<Filter> filters;
    for (int i = 0; i < size; ++i)
        filters.push_back(make_filter(i, width, float(width) / size));

    std::vector<float> rows(width * size);
    for (int channel = 0; channel < 3; ++channel) {
        #pragma omp parallel for
        for (int y = 0; y < width; ++y)
            for (int x = 0; x < size; ++x)
                rows[y * size + x] = sample(input + y * width, filters[x], 1);

        #pragma omp parallel for
        for (int y = 0; y < size; ++y)
            for (int x = 0; x < size; ++x)
                output[y * size + x] = sample(rows.data() + x, filters[y], size);

        input += width * width;
        output += size * size;
    }
}
