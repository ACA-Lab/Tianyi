#include <immintrin.h>

#include <cmath>
using V = __m256;
using I = __m256i;
static inline V mag(V x) { return _mm256_andnot_ps(_mm256_set1_ps(-0.0f), x); }
static inline I toint(V x) { return _mm256_cvttps_epi32(x); }
static inline I expv(V v) {
  return _mm256_and_si256(_mm256_srli_epi32(_mm256_castps_si256(v), 23),
                          _mm256_set1_epi32(255));
}
static inline V madd4(V s, V a, V b, V c, V d, V wa, V wb, V wc, V wd) {
  I e = _mm256_max_epi32(
      expv(s),
      _mm256_sub_epi32(
          _mm256_max_epi32(
              _mm256_max_epi32(expv(a) + expv(wa), expv(b) + expv(wb)),
              _mm256_max_epi32(expv(c) + expv(wc), expv(d) + expv(wd))),
          _mm256_set1_epi32(127)));
  a *= wa;
  b *= wb;
  c *= wc;
  d *= wd;
  e = _mm256_max_epi32(e, _mm256_set1_epi32(80));
  V scale = _mm256_castsi256_ps(
      _mm256_slli_epi32(_mm256_sub_epi32(_mm256_set1_epi32(278), e), 23));
  V step = _mm256_castsi256_ps(
      _mm256_slli_epi32(_mm256_sub_epi32(e, _mm256_set1_epi32(24)), 23));
  I v = _mm256_add_epi32(
      toint(s * scale),
      _mm256_add_epi32(_mm256_add_epi32(toint(a * scale), toint(b * scale)),
                       _mm256_add_epi32(toint(c * scale), toint(d * scale))));
  I z = _mm256_abs_epi32(v);
  I sh = _mm256_setzero_si256();
  for (int i = 24; i < 28; i++)
    sh = _mm256_sub_epi32(
        sh, _mm256_cmpgt_epi32(z, _mm256_set1_epi32((1 << i) - 1)));
  z = _mm256_sllv_epi32(_mm256_srlv_epi32(z, sh), sh);
  return _mm256_cvtepi32_ps(_mm256_sign_epi32(z, v)) * step;
}
extern "C" void conv(float* x, float* w, float* out, int n, int m, int k) {
#pragma omp parallel for num_threads(4) schedule(static)
  for (int i = 0; i < n; i++)
    for (int j = 0; j < m; j += 32) {
      V s[4] = {};
      for (int t = 0; t < k; t += 4) {
        V a = _mm256_set1_ps(x[i * k + t]),
          b = _mm256_set1_ps(x[i * k + t + 1]),
          c = _mm256_set1_ps(x[i * k + t + 2]),
          d = _mm256_set1_ps(x[i * k + t + 3]);
        for (int r = 0; r < 4; r++) {
          float* v = w + t * m + j + r * 8;
          s[r] = madd4(s[r], a, b, c, d, _mm256_loadu_ps(v),
                       _mm256_loadu_ps(v + m), _mm256_loadu_ps(v + 2 * m),
                       _mm256_loadu_ps(v + 3 * m));
        }
      }
      for (int r = 0; r < 4; r++)
        _mm256_storeu_ps(out + i * m + j + r * 8, s[r]);
    }
}
