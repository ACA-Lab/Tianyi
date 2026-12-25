#include <immintrin.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <vector>

// CoTracker uses align_corners=True and border padding for both spatial and time axes.
extern "C" void sample_border(const float *input, const float *grid, float *output, int n,
                              int c, int d, int h, int w, int dims, int count) {
    int sizes[3] = {w, h, d};
    int plane = d * h * w;
#pragma omp parallel for schedule(static)
    for (int p = 0; p < n * count; ++p) {
        int base = 0, stride = 1, step[3];
        float weights[3][2];
        for (int j = 0; j < dims; ++j) {
            float coord = ((grid[p * dims + j] + 1.f) * .5f) * (sizes[j] - 1);
            coord = std::fmin(std::fmax(coord, 0.f), float(sizes[j] - 1));
            int low = int(coord);
            weights[j][0] = (low + 1) - coord;
            weights[j][1] = coord - low;
            base += stride * low;
            step[j] = (low + 1 < sizes[j]) ? stride : 0;
            stride *= sizes[j];
        }
        int index[8];
        float factors[8];
        for (int k = 0; k < (1 << dims); ++k) {
            index[k] = base;
            float weight = 1.f;
            for (int j = 0; j < dims; ++j) {
                int high = (k >> j) & 1;
                weight *= weights[j][high];
                index[k] += step[j] * high;
            }
            factors[k] = weight;
        }
        for (int channel = 0; channel < c; ++channel) {
            int slice = p / count * c + channel;
            float accum = 0.f;
            for (int k = 0; k < (1 << dims); ++k)
                accum = std::fma(input[slice * plane + index[k]], factors[k], accum);
            output[slice * count + (p % count)] = accum;
        }
    }
}
// Keep each bilinear interpolation to a multiply and a single rounded FMA.
static inline float interpolate(float lower, float upper, float frac) {
    return std::fma(1.f - frac, lower, frac * upper);
}
extern "C" void resize_frames(const float *input, float *output, int frames, int h, int w,
                              int dh, int dw) {
    const float sy = float(h - 1) / (dh - 1), sx = float(w - 1) / (dw - 1);
#pragma omp parallel for schedule(static)
    for (int i = 0; i < frames * dh; ++i) {
        float y = sy * (i % dh);
        int lo = int(y), hi = std::min(lo + 1, h - 1);
        const float *first = input + (i / dh * h + lo) * w;
        const float *last = input + (i / dh * h + hi) * w;
        for (int j = 0; j < dw; ++j) {
            float x = sx * j;
            int l = int(x), r = std::min(l + 1, w - 1);
            float top = interpolate(first[l], first[r], x - l);
            float bottom = interpolate(last[l], last[r], x - l);
            output[i * dw + j] = interpolate(top, bottom, y - lo);
        }
    }
}

// Accumulate the CLIP softmax in the same 32 lanes as the FP16 CUDA kernel.
extern "C" void clip_softmax(const uint16_t *input, uint16_t *output, int rows, int width) {
    constexpr int rnd = _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC;
#pragma omp parallel for schedule(static)
    for (int r = 0; r < rows; ++r) {
        const auto src = input + r * width;
        auto dst = output + r * width;
        float maximum = -INFINITY;
        for (int k = 0; k < width; ++k)
            maximum = std::fmax(maximum, _cvtsh_ss(src[k]));
        float lanes[32] = {};
        std::vector<float> values(width);
        for (int k = 0; k < width; ++k) {
            values[k] = std::exp(_cvtsh_ss(src[k]) - maximum);
            lanes[k % 32] += values[k];
        }
        for (int half = 16; half > 0; half /= 2)
            for (int j = 0; j < half; ++j)
                lanes[j] += lanes[j + half];
        for (int k = 0; k < width; ++k)
            dst[k] = _cvtss_sh(values[k] / lanes[0], rnd);
    }
}
