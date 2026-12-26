#include <immintrin.h>

// The first causal slice has no history. For each kernel position the RGB
// products and running sum share an exponent with 25 fractional bits.
extern "C" void encode_rgb(const float* image, const float* weights, float* output) {
    constexpr int height = 480, width = 832;
    const auto one = _mm512_set1_ps(1.0f);
    #pragma omp parallel for num_threads(4) schedule(static)
    for (int channel = 0; channel < 96; ++channel) {
        for (int row = 0; row < height; ++row) {
            for (int col = 0; col < width; col += 16) {
                auto acc = _mm512_setzero_ps();
                for (int k = 0; k < 9; ++k) {
                    __m512 products[3];
                    auto peak = _mm512_max_ps(_mm512_abs_ps(acc), _mm512_set1_ps(0x1p-80f));
                    for (int c = 0; c < 3; ++c) {
                        int y = c * (height + 2) + row + k / 3;
                        auto x = _mm512_loadu_ps(image + y * (width + 2) + col + k % 3);
                        auto w = _mm512_set1_ps(weights[(channel * 3 + c) * 9 + k]);
                        products[c] = _mm512_mul_ps(x, w);
                        peak = _mm512_max_ps(peak, _mm512_abs_ps(products[c]));
                    }
                    auto exponent = _mm512_sub_ps(_mm512_getexp_ps(peak), _mm512_set1_ps(25.0f));
                    auto unit = _mm512_scalef_ps(one, exponent);
                    auto scale = _mm512_div_ps(one, unit);
                    auto sum = _mm512_cvttps_epi32(_mm512_mul_ps(acc, scale));
                    for (auto product : products) {
                        auto term = _mm512_cvttps_epi32(_mm512_mul_ps(product, scale));
                        sum = _mm512_add_epi32(sum, term);
                    }
                    auto rounded = _mm512_cvt_roundepi32_ps(sum, _MM_FROUND_TO_ZERO | _MM_FROUND_NO_EXC);
                    acc = _mm512_mul_ps(rounded, unit);
                }
                _mm512_storeu_ps(output + (channel * height + row) * width + col, acc);
            }
        }
    }
}
