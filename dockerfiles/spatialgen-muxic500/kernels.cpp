#include <cstring>
#include <queue>
#include <tuple>
#include <vector>

#include "c500-matmul.cpp"
#include "rasterization_utils.h"

// The second key block continues the first block's rescaled accumulator.
extern "C" void add_values(int heads, int rows, int width, const float* probs,
                           const float* values, float* out) {
    #pragma omp parallel for num_threads(4) schedule(static)
    for (int r = 0; r < heads * rows; ++r) {
        auto matrix = values + (r / rows) * width * 64;
        for (int col = 0; col < 64; col += 16) {
            auto acc = _mm512_loadu_ps(out + r * 64 + col);
            for (int i = 0; i < width; i += 8) {
                acc = accumulate<8, -80, false>(acc, probs + r * width + i, matrix + 64 * i + col, 64);
            }
            _mm512_storeu_ps(out + r * 64 + col, acc);
        }
    }
}

struct Moments {
    float mean = 0, sum = 0, count = 0;

    void add(float x) {
        float delta = x - mean;
        mean = std::fma(delta, 1.f / ++count, mean);
        sum = std::fma(delta, x - mean, sum);
    }

    void merge(const Moments& other) {
        float inv = 1.f / (count + other.count);
        float fraction = other.count * inv;
        float delta = other.mean - mean;
        sum = (sum + other.sum) + (delta * delta * count) * fraction;
        mean = std::fma(fraction, other.mean, mean * (count * inv));
        count += other.count;
    }
};

// CLIP uses four warps per token and reduces four adjacent channels at a time.
extern "C" void layer_norm(int rows, const float* x, const float* gamma, const float* bias,
                           float* y, const int8_t* corrections) {
    for (int r = 0; r < rows; ++r, x += 1024, y += 1024) {
        Moments lanes[128];
        for (int i = 0; i < 1024; ++i) lanes[i / 4 % 128].add(x[i]);
        for (int w = 0; w < 128; w += 32) {
            for (int d = 16; d; d /= 2) {
                for (int j = 0; j < d; ++j) lanes[w + j].merge(lanes[w + j + d]);
            }
        }
        lanes[0].merge(lanes[64]);
        lanes[32].merge(lanes[96]);
        lanes[0].merge(lanes[32]);
        float var = lanes[0].sum / 1024 + 1e-5f;
        float inv = float(1. / std::sqrt(double(var)));
        int index, bits;
        std::memcpy(&index, &var, sizeof(index));
        std::memcpy(&bits, &inv, sizeof(bits));
        bits += corrections[(index - (127 << 23)) & 0xffffff];
        std::memcpy(&inv, &bits, sizeof(bits));
        for (int i = 0; i < 1024; ++i) {
            y[i] = std::fma((x[i] - lanes[0].mean) * inv, gamma[i], bias[i]);
        }
    }
}

// Scan independent image rows, preserving the point order within each pixel.
extern "C" void rasterize(int count, int h, int w, int k, const float (*points)[3],
                          const float* radius, int* indices, float* depth, float* distances) {
    #pragma omp parallel for num_threads(8) schedule(dynamic, 2)
    for (int row = 0; row < h; ++row) {
        float y = PixToNonSquareNdc(h - 1 - row, h, w);
        std::vector<int> candidates;
        for (int p = 0; p < count; ++p) {
            float dy = points[p][1] - y;
            if (dy * dy < radius[p] * radius[p]) candidates.push_back(p);
        }
        for (int col = 0; col < w; ++col) {
            float x = PixToNonSquareNdc(w - 1 - col, w, h);
            std::priority_queue<std::tuple<float, int, float>> hits;
            for (int p : candidates) {
                auto [px, py, z] = points[p];
                if (z < 0) continue;
                float dx = px - x, dy = py - y;
                float d2 = dx * dx + dy * dy;
                if (d2 < radius[p] * radius[p]) {
                    hits.emplace(z, p, d2);
                    if (int(hits.size()) > k) hits.pop();
                }
            }
            while (!hits.empty()) {
                int i = (row * w + col) * k + hits.size() - 1;
                std::tie(depth[i], indices[i], distances[i]) = hits.top();
                hits.pop();
            }
        }
    }
}
