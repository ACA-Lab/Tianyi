#include <cfenv>

// Qwen2.5-VL projects each RGB patch across two frames of 14 x 14 pixels.
extern "C" void project_patches(const float *pixels, const float *weights,
                                float *output, int rows) {
    constexpr int plane = 2 * 14 * 14;
    constexpr int width = 1280;
#pragma omp parallel num_threads(4)
    {
        const int previous = std::fegetround();
        std::fesetround(FE_TOWARDZERO);
#pragma omp for
        for (int row = 0; row < rows; ++row) {
            const float *x = pixels + row * 3 * plane;
            for (int channel = 0; channel < width; ++channel) {
                const float *w = weights + channel * 3 * plane;
                float total = 0;
                for (int i = 0; i < plane; ++i) {
                    const double rgb = double(x[i]) * w[i]
                                     + double(x[i + plane]) * w[i + plane]
                                     + double(x[i + 2 * plane]) * w[i + 2 * plane];
                    // Round the accumulator once per RGB triple.
                    volatile float rounded = double(total) + rgb;
                    total = rounded;
                }
                output[row * width + channel] = total;
            }
        }
        std::fesetround(previous);
    }
}
