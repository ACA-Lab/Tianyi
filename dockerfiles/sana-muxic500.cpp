// Accumulate BF16 projections in groups of eight before rounding to BF16.
#include <mc_common.h>
#include <mc_runtime.h>
__device__ inline int exponent(float x) {
  return __float_as_int(x) & 0x7f800000;
}
__device__ inline float grouped_dot(float s, const float *a, const float *b) {
  int top = max(47 << 23, exponent(s));
  float p[8];
#pragma unroll
  for (int i = 0; i < 8; i++) {
    p[i] = a[i] * b[i];
    top = max(top, exponent(a[i]) + (exponent(b[i]) - (127 << 23)));
  }
  float scale = __int_as_float(int(278u << 23) - unsigned(top)),
        step = __int_as_float(top - (24 << 23));
  int z = __float2int_rz(s * scale);
#pragma unroll
  for (int i = 0; i < 8; i++)
    z += __float2int_rz(p[i] * scale);
  return __int2float_rz(z) * step;
}
__global__ void gemm(int m, int k, int n, const float *__restrict__ x,
                     const float *__restrict__ w, float *__restrict__ out) {
  __shared__ float xx[32][33], ww[32][33];
  const int tx = threadIdx.x, ty = threadIdx.y, l = ty * 16 + tx;
  const int r = blockIdx.y * 32, c = blockIdx.x * 32;
  float z[2][2] = {};
  for (int j = 0; j < k; j += 32) {
#pragma unroll
    for (int t = 0; t < 4; t++) {
      const int h = (l >> 5) + t * 8, g = l & 31;
      xx[h][g] = r + h < m && j + g < k ? x[(r + h) * k + j + g] : 0.f;
      ww[h][g] = j + h < k && c + g < n ? w[(j + h) * n + c + g] : 0.f;
    }
    __syncthreads();
#pragma unroll 1
    for (int offset = 0; offset < 32; offset += 8) {
      if (j + offset >= k)
        break;
      float a[2][8], b[2][8];
#pragma unroll
      for (int u = 0; u < 2; u++) {
#pragma unroll
        for (int i = 0; i < 8; i++) {
          a[u][i] = xx[ty + 16 * u][offset + i];
          b[u][i] = ww[offset + i][tx + 16 * u];
        }
      }
#pragma unroll
      for (int u = 0; u < 2; u++) {
#pragma unroll
        for (int v = 0; v < 2; v++)
          z[u][v] = grouped_dot(z[u][v], a[u], b[v]);
      }
    }
    __syncthreads();
  }
  for (int u = 0; u < 2; u++)
    for (int v = 0; v < 2; v++) {
      int row = r + ty + 16 * u, col = c + tx + 16 * v;
      if (row < m && col < n)
        out[row * n + col] = z[u][v];
    }
}
extern "C" int projection(int m, int k, int n, const float *x, const float *w,
                          float *out, mcStream_t stream) {
  if (m <= 0 || n <= 0 || k <= 0 || k % 8)
    return -1;
  gemm<<<dim3((n + 31) / 32, (m + 31) / 32), dim3(16, 16), 0, stream>>>(
      m, k, n, x, w, out);
  return int(mcGetLastError());
}

// SANA uses non-affine layer normalization across the hidden dimension.
#include <cmath>
#include <cstring>
struct Moments {
  float m{}, v{}, n{};
  void add(float x) {
    float d = x - m;
    ++n;
    m = std::fma(d, 1.f / n, m);
    v = std::fma(d, x - m, v);
  }
  void merge(Moments b) {
    if (b.n == 0)
      return;
    if (n == 0) {
      *this = b;
      return;
    }
    float inv = 1.f / (n + b.n), u = n * inv, t = b.n * inv, d = b.m - m;
    v = std::fma(d * d * n, t, v + b.v);
    m = std::fma(t, b.m, m * u);
    n += b.n;
  }
};
extern "C" void layer_norm(int n, float *x, float *y, int width,
                           const signed char *corr) {
  for (int i = 0; i < n; i++, x += width, y += width) {
    Moments z[128] = {};
    for (int j = 0; j < width; j++)
      z[j / 4 % 128].add(x[j]);
    for (int w = 0; w < 128; w += 32)
      for (int d = 16; d > 0; d /= 2)
        for (int j = 0; j < d; j++)
          z[w + j].merge(z[w + j + d]);
    for (int d = 64; d >= 32; d /= 2)
      for (int j = 0; j < d; j += 32)
        z[j].merge(z[j + d]);
    float t = z[0].v / width + 1e-6f;
    float inv = float(1. / std::sqrt(double(t)));
    int v, o;
    memcpy(&v, &t, 4);
    memcpy(&o, &inv, 4);
    o += corr[(v - (127 << 23)) & 0xffffff];
    memcpy(&inv, &o, 4);
    for (int j = 0; j < width; j++)
      y[j] = (x[j] - z[0].m) * inv;
  }
}
