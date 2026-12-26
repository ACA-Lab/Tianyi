#include <immintrin.h>

// The T5 kernel packs 16 output channels together. Each group of eight
// products shares a 24-bit fixed-point scale with the running sum.
extern "C" void project(const float* inputs, const float* weights, float* output,
                        int rows, int width, int channels) {
    const auto one = _mm512_set1_ps(1.0f);
    #pragma omp parallel for num_threads(12) schedule(static)
    for (int j = 0; j < channels; j += 16) {
        const auto block = weights + j * width;
        for (int i = 0; i < rows; ++i) {
            const auto row = inputs + i * width;
            auto acc = _mm512_setzero_ps();
            for (int k = 0; k < width; k += 8) {
                __m512 products[8];
                auto peak = _mm512_abs_ps(acc);
                for (int t = 0; t < 8; ++t) {
                    auto x = _mm512_set1_ps(row[k + t]);
                    auto w = _mm512_loadu_ps(block + (k + t) * 16);
                    products[t] = _mm512_mul_ps(x, w);
                    auto exponent = _mm512_add_ps(_mm512_getexp_ps(x), _mm512_getexp_ps(w));
                    peak = _mm512_max_ps(_mm512_scalef_ps(one, exponent), peak);
                }
                auto e = _mm512_max_ps(_mm512_getexp_ps(peak), _mm512_set1_ps(-99.0f));
                auto unit = _mm512_scalef_ps(one, _mm512_sub_ps(e, _mm512_set1_ps(24.0f)));
                auto scale = _mm512_div_ps(one, unit);
                auto sum = _mm512_cvttps_epi32(_mm512_mul_ps(acc, scale));
                for (auto product : products) {
                    auto term = _mm512_cvttps_epi32(_mm512_mul_ps(product, scale));
                    sum = _mm512_add_epi32(sum, term);
                }
                auto rounded = _mm512_cvt_roundepi32_ps(sum, _MM_FROUND_TO_ZERO | _MM_FROUND_NO_EXC);
                acc = _mm512_mul_ps(rounded, unit);
            }
            _mm512_storeu_ps(output + i * channels + j, acc);
        }
    }
}
