#include <immintrin.h>

#include <cmath>
extern "C" void conv(float* x, float* w, float* y, int m, int* ix) {
#pragma omp parallel for num_threads(4) schedule(static)
  for (int i = 0; i < m; i++)
    for (int j = 0; j < 256; j += 8) {
      auto z = _mm256_setzero_ps();
      for (int k = 0; k < 27; k++) {
        int h = ix[k];
        z = _mm256_fmadd_ps(_mm256_set1_ps(x[i * 27 + h]),
                            _mm256_loadu_ps(w + h * 256 + j), z);
      }
      _mm256_storeu_ps(y + i * 256 + j, z);
    }
}
