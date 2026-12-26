#include <immintrin.h>
using V = __m256;
using I = __m256i;
static inline I expv(V v) {
  return _mm256_and_si256(_mm256_srli_epi32(_mm256_castps_si256(v), 23),
                          _mm256_set1_epi32(255));
}
extern "C" void accum180(float* x, float* w, float* out, int n, int m, int k) {
#pragma omp parallel for num_threads(4) schedule(static)
  for (int i = 0; i < n; i++)
    for (int j = 0; j < m; j += 32) {
      V s[4];
      for (int r = 0; r < 4; r++)
        s[r] = _mm256_loadu_ps(out + i * m + j + r * 8);
      for (int t = 0; t < k; t += 8) {
        for (int r = 0; r < 4; r++) {
          V p[8];
          I e = _mm256_max_epi32(expv(s[r]), _mm256_set1_epi32(60));
#pragma GCC unroll 8
          for (int h = 0; h < 8; h++) {
            V a = _mm256_set1_ps(x[i * k + t + h]),
              b = _mm256_loadu_ps(w + (t + h) * m + j + r * 8);
            p[h] = a * b;
            e = _mm256_max_epi32(
                e, _mm256_sub_epi32(_mm256_add_epi32(expv(a), expv(b)),
                                    _mm256_set1_epi32(127)));
          }
          V scale = _mm256_castsi256_ps(_mm256_slli_epi32(
              _mm256_sub_epi32(_mm256_set1_epi32(278), e), 23));
          V step = _mm256_castsi256_ps(_mm256_slli_epi32(
              _mm256_sub_epi32(e, _mm256_set1_epi32(24)), 23));
          I v = _mm256_cvttps_epi32(s[r] * scale);
#pragma GCC unroll 8
          for (int h = 0; h < 8; h++)
            v = _mm256_add_epi32(v, _mm256_cvttps_epi32(p[h] * scale));
          I z = _mm256_abs_epi32(v), sh = _mm256_setzero_si256();
          for (int h = 24; h < 29; h++)
            sh = _mm256_sub_epi32(
                sh, _mm256_cmpgt_epi32(z, _mm256_set1_epi32((1 << h) - 1)));
          z = _mm256_sllv_epi32(_mm256_srlv_epi32(z, sh), sh);
          s[r] = _mm256_cvtepi32_ps(_mm256_sign_epi32(z, v)) * step;
        }
      }
      for (int r = 0; r < 4; r++)
        _mm256_storeu_ps(out + i * m + j + r * 8, s[r]);
    }
}
