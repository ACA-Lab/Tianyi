#include <cfenv>

// Each RGB patch spans two 14 x 14 frames. Round once per spatial-temporal
// position after accumulating its three channel products.
extern "C" void project(const float *pixels, const float *weights, float *out, int rows) {
    constexpr int plane = 2 * 14 * 14;
    constexpr int channels = 1280;
#pragma omp parallel num_threads(4)
    {
        const int rounding = std::fegetround();
        std::fesetround(FE_TOWARDZERO);
#pragma omp for
        for (int row = 0; row < rows; ++row) {
            const float *x = pixels + row * 3 * plane;
            for (int col = 0; col < channels; ++col) {
                const float *w = weights + col * 3 * plane;
                float value = 0;
                for (int i = 0; i < plane; ++i) {
                    double rgb = double(x[i]) * w[i]
                               + double(x[i + plane]) * w[i + plane]
                               + double(x[i + 2 * plane]) * w[i + 2 * plane];
                    volatile float rounded = double(value) + rgb;
                    value = rounded;
                }
                out[row * channels + col] = value;
            }
        }
        std::fesetround(rounding);
    }
}
