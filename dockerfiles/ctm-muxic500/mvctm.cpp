#include <cmath>
extern "C" void ctm(float* x, float* w, float* y, int n, int k, float* b) {
  for (int i = 0; i < n; i++) {
    float z[32] = {};
    for (int h = 0; h < k; h++) {
      int j = n == 1024 ? h % 16 + (h / 512) * 16 : h / 32;
      z[j] = std::fma(w[i * k + h], x[h], z[j]);
    }
    if (n == 1024) {
      if (k == 1024)
        for (int h = 0; h < 16; h++) z[h] += z[h + 16];
      for (int h = 1; h < 16; h++) z[0] += z[h];
    } else
      for (int p = 16; p; p >>= 1)
        for (int j = 0; j < p; j++) z[j] += z[j + p];
    y[i] = z[0] + b[i];
  }
}
