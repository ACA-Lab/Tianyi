#include <algorithm>
#include <cmath>

namespace {
constexpr float a = -0.75f;

float inner(float x) {
    return std::fma(std::fma(a + 2, x, -(a + 3)) * x, x, 1.f);
}

float outer(float x) {
    return std::fma(std::fma(std::fma(a, x, -5 * a), x, 8 * a), x, -4 * a);
}

struct Cubic {
    int index[4];
    float weights[4];

    Cubic(int position, int size, float scale) {
        float x = std::fma(scale, position + 0.5f, -0.5f);
        int left = std::floor(x);
        float t = x - left;
        weights[0] = outer(t + 1);
        weights[1] = inner(t);
        weights[2] = inner(1 - t);
        weights[3] = outer(2 - t);
        for (int j = 0; j < 4; ++j) {
            index[j] = std::clamp(left + j - 1, 0, size - 1);
        }
    }

    float interpolate(const float *v) const {
        float s = std::fma(v[0], weights[0], v[1] * weights[1]);
        return std::fma(v[3], weights[3], std::fma(v[2], weights[2], s));
    }
};
}  // namespace

extern "C" void resize(const float *input, float *output, int size, int target,
                       int channels, float scale) {
#pragma omp parallel for num_threads(4)
    for (int i = 0; i < target * target; ++i) {
        Cubic row(i / target, size, scale);
        Cubic col(i % target, size, scale);
        for (int k = 0; k < channels; ++k) {
            float vertical[4];
            for (int r = 0; r < 4; ++r) {
                float horizontal[4];
                for (int j = 0; j < 4; ++j) {
                    int p = row.index[r] * size + col.index[j];
                    horizontal[j] = input[p * channels + k];
                }
                vertical[r] = col.interpolate(horizontal);
            }
            output[i * channels + k] = row.interpolate(vertical);
        }
    }
}
