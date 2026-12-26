#include <immintrin.h>
#include <math.h>
#include <stdint.h>
// Columns are independent outputs. Inputs are FP16 values expanded to FP32.
typedef __m256 V;
typedef __m256i I;
#define vec(x) _mm256_set1_ps(x)
#define ivec(x) _mm256_set1_epi32(x)
static inline V mag(V x) { return _mm256_andnot_ps(vec(-0.f), x); }
static inline I trunc8(V x) { return _mm256_cvttps_epi32(x); }
// Align each group of eight products with the running sum before truncation.
static inline V mma8(const float *x, const float *b, int stride, V acc) {
    V v[8], peak = mag(acc);
#pragma GCC unroll 8
    for (int t = 0; t < 8; t++) {
        v[t] = _mm256_mul_ps(vec(x[t]), _mm256_loadu_ps(b + t * stride));
        peak = _mm256_max_ps(peak, mag(v[t]));
    }
    peak = _mm256_max_ps(peak, vec(0x1p-48f));
    I exp = _mm256_and_si256(_mm256_castps_si256(peak), ivec(0x7f800000));
    V scale = _mm256_castsi256_ps(_mm256_sub_epi32(ivec(0x8b000000), exp));
    V inv = _mm256_castsi256_ps(_mm256_sub_epi32(exp, ivec(24 << 23)));
    I sum = trunc8(acc * scale);
#pragma GCC unroll 8
    for (int t = 0; t < 8; t++)
        sum = _mm256_add_epi32(sum, trunc8(v[t] * scale));
    V f = _mm256_cvtepi32_ps(sum);
    I over = _mm256_cmpgt_epi32(trunc8(mag(f)), _mm256_abs_epi32(sum));
    return _mm256_castsi256_ps(_mm256_add_epi32(_mm256_castps_si256(f), over)) * inv;
}
void attention(const float *q, const float *kt, const float *v, float *out, int rows, int n,
               int stride, int threads) {
    const float scale = 0.125f * 1.4426950408889634f;
#pragma omp parallel for num_threads(threads) schedule(static)
    for (int i = 0; i < rows; i++) {
        V a[8];
        for (int t = 0; t < 8; t++)
            a[t] = vec(0.f);
        // Match the four partial softmax sums and the reverse order of key tiles.
        float den[4] = {0}, mx = -INFINITY;
        for (int j = (n - 1) / 128 * 128; j >= 0; j -= 128) {
            float scores[128], p[128] = {0};
            float m = mx;
            int count = n - j < 128 ? n - j : 128;
            for (int h = 0; h < count; h += 8) {
                V y = vec(0.f);
                for (int z = 0; z < 64; z += 8)
                    y = mma8(q + i * 64 + z, kt + z * stride + j + h, stride, y);
                _mm256_storeu_ps(scores + h, y);
            }
            for (int h = 0; h < count; h++)
                m = fmaxf(m, scores[h]);
            float correction = exp2f((mx - m) * scale);
            for (int l = 0; l < 4; l++)
                den[l] *= correction;
            for (int h = 0; h < count; h++) {
                float e = exp2f(fmaf(scores[h], scale, -m * scale));
                den[(h / 2) % 4] += e;
                p[h] = _cvtsh_ss(_cvtss_sh(e, 0));
            }
            for (int t = 0; t < 8; t++)
                a[t] *= vec(correction);
            for (int h = 0; h < count; h += 8)
                for (int t = 0; t < 8; t++)
                    a[t] = mma8(p + h, v + (j + h) * 64 + 8 * t, 64, a[t]);
            mx = m;
        }
        V inv = vec(1.f / ((den[0] + den[2]) + (den[1] + den[3])));
        for (int t = 0; t < 8; t++)
            _mm256_storeu_ps(out + i * 64 + t * 8,
                             _mm256_cvtph_ps(_mm256_cvtps_ph(a[t] * inv, 0)));
    }
}

void input_projection(float *restrict out, const float *restrict x, const float *restrict w,
                      const float *restrict b) {
    for (int i = 0; i < 4096; i++) {
        float *y = out + 1024 * i;
        for (int j = 0; j < 1024; j++)
            y[j] = 0;
        for (int k = 0; k < 8; k++)
            for (int j = 0; j < 1024; j++)
                y[j] = __builtin_fmaf(x[i * 8 + k], w[k * 1024 + j], y[j]);
        for (int j = 0; j < 1024; j++)
            y[j] += b[j];
    }
}

// The second linear layer reduces its two 512-element halves separately.
void time_projection(const float *x, const float *w, const float *bias, float *y, int n) {
    for (int j = 0; j < 1024; j++) {
        float a[16] = {0}, b[16] = {0};
        for (int k = 0; k < (n == 1024 ? 512 : n); k += 16)
            for (int i = 0; i < 16; i++)
                a[i] = __builtin_fmaf(x[k + i], w[j * n + k + i], a[i]);
        if (n == 1024) {
            for (int k = 512; k < 1024; k += 16)
                for (int i = 0; i < 16; i++)
                    b[i] = __builtin_fmaf(x[k + i], w[j * n + k + i], b[i]);
            for (int i = 0; i < 16; i++)
                a[i] += b[i];
        }
        float s = a[0];
        for (int i = 1; i < 16; i++)
            s += a[i];
        y[j] = s + bias[j];
    }
}
int silu(const float *x, float *y, const float *table) {
    for (int i = 0; i < 1024; i++) {
        float a = -x[i];
        if (!isfinite(a) || fabsf(a) > 85.f)
            return 1;
        // Split exp(-x) at an integer power of two. The table covers [0, 1).
        float t = fmaf(a, 1.4426950216293335f / 252.f, .5f);
        int n = (int)floor((double)t * 252.) - 126;
        float r = fmaf(a, 1.4426950216293335f, -(float)n);
        r = fmaf(a, 1.925963033500011e-08f, r);
        if (!(r >= 0.f && r < 1.001f))
            return 2;
        int j = (int)(r * 16777216.f);
        float e = ldexpf(table[j & 0xffffff], n + (j >> 24));
        y[i] = x[i] / (1.f + e);
    }
    return 0;
}
