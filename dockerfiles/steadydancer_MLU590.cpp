#include <algorithm>
#include <cmath>
#include <cstring>
#include <immintrin.h>
// LayerNorm uses 128 lanes, each reducing four adjacent FP16 values at a time.
struct Moments {
    float m = 0, s = 0, n = 0;
    void add(float x) {
        float d = x - m;
        n += 1;
        m = std::fma(d, 1.f / n, m);
        s = std::fma(d, x - m, s);
    }
    void merge(Moments b) {
        float d = b.m - m;
        float f = n * (1.f / (n + b.n));
        m = std::fma(b.m, b.n * (1.f / (n + b.n)), m * f);
        float a = d * d * b.n;
        s = std::fma(a, f, s + b.s);
        n += b.n;
    }
};
extern "C" void norm1280(const unsigned short *x, const float *w, const float *b,
                         unsigned short *y, const int *table) {
    for (int i = 0; i < 257; i++) {
        Moments s[128];
        for (int k = 0; k < 1280; k++)
            s[(k / 4) % 128].add(_cvtsh_ss(x[k]));
        for (int step = 16; step; step /= 2)
            for (int j = 0; j < 128; j += 32)
                for (int l = 0; l < step; l++)
                    s[j + l].merge(s[j + l + step]);
        for (int step = 64; step >= 32; step /= 2)
            for (int j = 0; j < step; j += 32)
                s[j].merge(s[j + step]);
        float v = s[0].s / 1280 + 1.e-5f;
        int t;
        memcpy(&t, &v, 4);
        t -= 127 << 23;
        int r = table[t & 0xffffff] - (t >> 24) * 8388608;
        float inv;
        memcpy(&inv, &r, 4);
        for (int j = 0; j < 1280; j++) {
            float d = _cvtsh_ss(x[j]) - s[0].m;
            float a = std::fma(d * inv, w[j], b[j]);
            y[j] = _cvtss_sh(a, 0);
        }
        x += 1280;
        y += 1280;
    }
}

// FA2 reverse 64-key blocks. Each lane owns two adjacent keys per 8-key group.
extern "C" void update_sum(int rows, float *sum, const float *alpha, const float *p) {
    for (int r = 0; r < rows; ++r) {
        for (int lane = 0; lane < 4; ++lane) {
            const float *v = p + 64 * r + 2 * lane;
            float x = std::fma(sum[4 * r + lane], alpha[r], v[0]);
            x += v[1];
            for (int k = 8; k < 64; k += 8) {
                x += v[k];
                x += v[k + 1];
            }
            sum[4 * r + lane] = x;
        }
    }
}

// VAE uses separate products. Keep contraction disabled for the 480 to 464 resize.
static inline float c1(float x) {
    constexpr float a = -.75f;
    return ((a + 2) * x - (a + 3)) * x * x + 1;
}
static inline float c2(float x) {
    constexpr float a = -.75f;
    return ((a * x - 5 * a) * x + 8 * a) * x - 4 * a;
}
extern "C" void resize_frame(const float *x, float *y) {
    for (int h = 0; h < 464; h++) {
        float s = 480.f / 464.f;
        float f = s * (h + .5f) - .5f;
        int i = int(f);
        float t = f - i;
        float k[] = {c2(1 + t), c1(t), c1(1 - t), c2(2 - t)};
        for (int w = 0; w < 832; ++w) {
            float a[4];
            for (int j = 0; j < 4; j++)
                a[j] = x[std::clamp(i + j - 1, 0, 479) * 832 + w];
            float z = a[0] * k[0];
            for (int j = 1; j < 4; j++)
                z = a[j] * k[j] + z;
            y[h * 832 + w] = z;
        }
    }
}
