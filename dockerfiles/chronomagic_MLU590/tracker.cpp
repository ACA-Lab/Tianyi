#include <immintrin.h>
extern "C" void project(int depth, int n, int width, const float *x, const float *w, const float *b,
                        float *out) {
#pragma omp parallel for schedule(static)
    for (int i = 0; i < n; i++) {
        for (int j = 0; j < width; j += 64) {
            __m256 acc[8];
            for (int a = 0; a < 8; a++)
                acc[a] = _mm256_setzero_ps();
            for (int k = 0; k < depth; k++) {
                auto v = _mm256_set1_ps(x[i * depth + k]);
                for (int a = 0; a < 8; a++)
                    acc[a] = _mm256_fmadd_ps(v, _mm256_loadu_ps(w + k * width + j + a * 8), acc[a]);
            }
            for (int a = 0; a < 8; a++)
                _mm256_storeu_ps(out + i * width + j + a * 8,
                                 _mm256_add_ps(acc[a], _mm256_loadu_ps(b + j + a * 8)));
        }
    }
}
extern "C" void stripe(int depth, int n, int width, const float *x, const float *w, const float *b,
                       float *out) {
#pragma omp parallel for schedule(static)
    for (int i = 0; i < n; i++)
        for (int j = 0; j < width; j += 16) {
            __m256 acc[4][2] = {};
            for (int k = 0; k < depth; k++) {
                auto v = _mm256_set1_ps(x[i * depth + k]);
                int g = (k / 8) % 4;
                for (int a = 0; a < 2; a++)
                    acc[g][a] =
                        _mm256_fmadd_ps(v, _mm256_loadu_ps(w + k * width + j + a * 8), acc[g][a]);
            }
            for (int a = 0; a < 2; a++) {
                auto s = _mm256_add_ps(_mm256_add_ps(acc[0][a], acc[1][a]),
                                       _mm256_add_ps(acc[2][a], acc[3][a]));
                _mm256_storeu_ps(out + i * width + j + a * 8,
                                 _mm256_add_ps(s, _mm256_loadu_ps(b + j + a * 8)));
            }
        }
}
#include <algorithm>
#include <cmath>
extern "C" void correlate(int S, int N, int H, int W, int level, const float *f, const float *t,
                          const float *xy, float *out) {
#pragma omp parallel for schedule(static)
    for (int idx = 0; idx < S * N; idx++) {
        int s = idx / N;
        const float *a = t + idx * 128, *x = f + s * H * W * 128;
        const float scale = 1.f / (1 << level);
        auto pos = [](float v, int d) {
            float u = v * (2.f / (d - 1)) - 1.f;
            return std::min(float(d - 1), std::max(0.f, (u + 1.f) * .5f * (d - 1)));
        };
        int cols[7], rows[7];
        float dx[7], dy[7];
        for (int i = 0; i < 7; i++) {
            float u = pos(xy[2 * idx] * scale + (i - 3), W),
                  v = pos(xy[2 * idx + 1] * scale + (i - 3), H);
            cols[i] = int(u);
            rows[i] = int(v);
            dx[i] = u - cols[i];
            dy[i] = v - rows[i];
        }
        float z[8][8];
        for (int j = 0; j < 8; j++) {
            int y = j == 7 ? std::min(H - 1, rows[6] + 1) : rows[j];
            int start = std::min(W - 8, cols[0]);
            __m256 sum = _mm256_setzero_ps();
            for (int k = 0; k < 128; k++)
                sum = _mm256_fmadd_ps(_mm256_set1_ps(a[k]),
                                      _mm256_loadu_ps(x + (k * H + y) * W + start), sum);
            _mm256_storeu_ps(z[j], _mm256_mul_ps(sum, _mm256_set1_ps(1.f / std::sqrt(128.f))));
        }
        for (int i = 0; i < 7; i++)
            for (int j = 0; j < 7; j++) {
                int start = std::min(W - 8, cols[0]), l = cols[i] - start,
                    r = std::min(W - 1, cols[i] + 1) - start;
                int b = std::min(H - 1, rows[j] + 1);
                auto at = [&](int y, int c) {
                    int row = y == rows[j] ? j : j + 1;
                    if (c >= 0 && c < 8 &&
                        (row == 7 ? std::min(H - 1, rows[6] + 1) : rows[row]) == y)
                        return z[row][c];
                    float val = 0;
                    for (int k = 0; k < 128; k++)
                        val = std::fma(a[k], x[(k * H + y) * W + start + c], val);
                    return val * (1.f / std::sqrt(128.f));
                };
                float p = dx[i], q = dy[j];
                float v = at(rows[j], l) * ((1 - p) * (1 - q));
                v = std::fma(at(rows[j], r), p * (1 - q), v);
                v = std::fma(at(b, l), (1 - p) * q, v);
                out[idx * 49 + i * 7 + j] = std::fma(at(b, r), p * q, v);
            }
    }
}
