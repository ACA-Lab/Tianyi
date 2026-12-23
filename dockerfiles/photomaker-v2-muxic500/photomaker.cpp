#include <common/maca_fp16.h>
#include <mc_common.h>
#include <mc_runtime.h>

#include <cmath>
__device__ inline int exponent(float x) {
  return __float_as_int(x) & 0x7f800000;
}
// Round each eight-product group to a shared exponent before accumulating.
__device__ inline float dot8(float s, const float *a, const float *b) {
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
  for (int i = 0; i < 8; i++) z += __float2int_rz(p[i] * scale);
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
      if (j + offset >= k) break;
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
        for (int v = 0; v < 2; v++) z[u][v] = dot8(z[u][v], a[u], b[v]);
      }
    }
    __syncthreads();
  }
  for (int u = 0; u < 2; u++)
    for (int v = 0; v < 2; v++) {
      int row = r + ty + 16 * u, col = c + tx + 16 * v;
      if (row < m && col < n) out[row * n + col] = z[u][v];
    }
}
extern "C" int project(int m, int k, int n, const float *x, const float *w,
                       float *out, mcStream_t stream) {
  if (m <= 0 || n <= 0 || k <= 0 || k % 8) return -1;
  gemm<<<dim3((n + 31) / 32, (m + 31) / 32), dim3(16, 16), 0, stream>>>(
      m, k, n, x, w, out);
  return int(mcGetLastError());
}

__device__ inline float halfround(float x) {
  return __half2float(__float2half_rn(x));
}

__device__ inline float ex(float x, const float *table) {
  if (x > -0x1p-26f) return 1.f;
  if (!(x > -150.f)) return 0.f;
  return table[__float_as_int(-x) - (101 << 23)];
}
__device__ inline float qk(const float *q, const float *kt, int M, int i) {
  if (i >= M) return -INFINITY;
  float s = 0;
#pragma unroll 1
  for (int j = 0; j < 64; j += 8) {
    float b[8];
#pragma unroll
    for (int u = 0; u < 8; u++) b[u] = kt[(j + u) * M + i];
    s = dot8(s, q + j, b);
  }
  return s;
}
template <int Width = 128>
__device__ inline float pv(float s, const float *a, const float *v, int n,
                           int d) {
#pragma unroll 1
  for (int j = 0; j < Width; j += 8) {
    float b[8];
#pragma unroll
    for (int u = 0; u < 8; u++) b[u] = j + u < n ? v[(j + u) * 64 + d] : 0.f;
    s = dot8(s, a + j, b);
  }
  return s;
}
__device__ inline float denstep(float h, float alpha, const float *a, int t) {
  h = fmaf(h, alpha, a[2 * t]);
#pragma unroll
  for (int u = 1; u < 32; u++) h += a[(u / 2) * 8 + t * 2 + u % 2];
  return h;
}
constexpr float C = float(1.4426950408889634 / 8);
__global__ void att(int M, int N, const float *Q, const float *K,
                    const float *V, float *Z, const float *tab) {
  int r = blockIdx.x, b = r / M, t = threadIdx.x;
  __shared__ float a[128], red[64], den[4];
  float z = 0, ma = -INFINITY, h = 0;
  for (int j = (N - 1) / 128 * 128; j >= 0; j -= 128) {
    float x = qk(Q + r * 64, K + b * N * 64, N, j + t);
    float y = qk(Q + r * 64, K + b * N * 64, N, j + t + 64);
    red[t] = fmaxf(x, y);
    __syncthreads();
#pragma unroll
    for (int w = 32; w; w >>= 1) {
      if (t < w) red[t] = fmaxf(red[t], red[t + w]);
      __syncthreads();
    }
    float old = ma;
    ma = fmaxf(ma, red[0]);
    float alpha = ex((old - ma) * C, tab);
    a[t] = x = ex(x * C - ma * C, tab);
    a[t + 64] = y = ex(y * C - ma * C, tab);
    __syncthreads();
    if (t < 4) h = denstep(h, alpha, a, t);
    __syncthreads();
    a[t] = halfround(x);
    a[t + 64] = halfround(y);
    __syncthreads();
    z = pv(z * alpha, a, V + (b * N + j) * 64, N - j, t);
    __syncthreads();
  }
  if (t < 4) den[t] = h;
  __syncthreads();
  Z[r * 64 + t] = z * __fdiv_rn(1.f, (den[0] + den[2]) + (den[1] + den[3]));
}
extern "C" int attention(int B, int M, int N, const float *Q, const float *K,
                         const float *V, float *Z, const float *tab,
                         mcStream_t stream) {
  att<<<B * M, 64, 0, stream>>>(M, N, Q, K, V, Z, tab);
  return int(mcGetLastError());
}

__global__ void causal77(const float *Q, const float *K, const float *V,
                         float *Z, const float *tab) {
  int r = blockIdx.x, b = r / 77, t = threadIdx.x;
  __shared__ float a[64], red[64], den[8];
  float z = 0, ma = -INFINITY, d = 0;
  for (int j = 0; j <= r % 77; j += 64) {
    float x = j + t <= r % 77 ? qk(Q + r * 64, K + b * 77 * 64, 77, j + t) * C
                              : -INFINITY;
    red[t] = x;
    __syncthreads();
#pragma unroll
    for (int w = 32; w; w >>= 1) {
      if (t < w) red[t] = fmaxf(red[t], red[t + w]);
      __syncthreads();
    }
    float old = ma;
    ma = fmaxf(ma, red[0]);
    float alpha = ex(old - ma, tab);
    a[t] = x = ex(x - ma, tab);
    __syncthreads();
    if (t < 8) {
      float v = 0;
#pragma unroll
      for (int l = 0; l < 8; l++)
        v += a[t / 4 * 32 + (l / 2) * 8 + t % 4 * 2 + l % 2];
      den[t] = v;
    }
    __syncthreads();
    d = d * alpha + (((den[0] + den[1]) + (den[2] + den[3])) +
                     ((den[4] + den[5]) + (den[6] + den[7])));
    a[t] = halfround(x);
    __syncthreads();
    z *= alpha;
#pragma unroll 1
    for (int l = 0; l < 64 && l + j < 77; l += 8) {
      float h[8];
#pragma unroll
      for (int u = 0; u < 8; u++)
        h[u] = j + l + u < 77 ? V[((b * 77 + j + l + u) * 64) + t] : 0.f;
      z = dot8(z, a + l, h);
    }
    __syncthreads();
  }
  Z[r * 64 + t] = z * __fdiv_rn(1.f, d);
}
extern "C" int causal_attention(int B, const float *Q, const float *K,
                                const float *V, float *Z, const float *tab,
                                mcStream_t stream) {
  causal77<<<B * 77, 64, 0, stream>>>(Q, K, V, Z, tab);
  return int(mcGetLastError());
}
// Correctly rounded intermediate using the existing signed ULP data.
__device__ inline float vlog(float x, const int *d) {
  int j = __float_as_int(x) - (127 << 23);
  float r = (float)log((double)x);
  if (j < 0 || j >= (8 << 23)) return r;
  return __int_as_float(__float_as_int(r) + d[j]);
}
__device__ inline float mlog(float x, const signed char *d) {
  int j = __float_as_int(x) - (127 << 23);
  float r = (float)log((double)x);
  if (j < 0 || j >= (1 << 23)) return r;
  return __int_as_float(__float_as_int(r) + (int)d[(33 << 23) + j]);
}
__device__ inline float mexp(float x, const signed char *d) {
  float r = (float)exp((double)x);
  if (x > -0x1p-26f || x <= -128.f) return r;
  int j = __float_as_int(-x) - (101 << 23);
  return __int_as_float(__float_as_int(r) + (int)d[j]);
}
__global__ void vision257(const float *Q, const float *K, const float *V,
                          float *Z, const float *tab, const int *ld,
                          const signed char *sd) {
  int r = blockIdx.x, b = r / 257, t = threadIdx.x;
  __shared__ float a[256], red[64], den[4];
  float local[4], mx = -INFINITY;
#pragma unroll
  for (int j = 0; j < 4; ++j) {
    local[j] = qk(Q + r * 64, K + b * 257 * 64, 257, j * 64 + t);
    mx = fmaxf(mx, local[j]);
  }
  red[t] = mx;
  __syncthreads();
#pragma unroll
  for (int w = 32; w; w >>= 1) {
    if (t < w) red[t] = fmaxf(red[t], red[t + w]);
    __syncthreads();
  }
  float top = red[0];
#pragma unroll
  for (int j = 0; j < 4; ++j)
    a[64 * j + t] = local[j] = ex(local[j] * C - top * C, tab);
  __syncthreads();
  if (t < 4) {
    float h = 0;
#pragma unroll
    for (int j = 0; j < 64; ++j) h += a[(j / 2) * 8 + t * 2 + j % 2];
    den[t] = h;
  }
  if (t == 4) red[1] = qk(Q + r * 64, K + b * 257 * 64, 257, 256);
  __syncthreads();
  float total = (den[0] + den[2]) + (den[1] + den[3]);
#pragma unroll
  for (int j = 0; j < 4; ++j) a[64 * j + t] = halfround(local[j]);
  __syncthreads();
  float z = pv(0.f, a, V + b * 257 * 64, 256, t);
  z = pv(z, a + 128, V + (b * 257 + 128) * 64, 128, t);
  float l = top * .125f + vlog(total, ld), h = red[1] * .125f;
  float mx2 = fmaxf(l, h);
  float mix = mx2 + mlog(mexp(l - mx2, sd) + mexp(h - mx2, sd), sd);
  Z[r * 64 + t] = fmaf(V[(b * 257 + 256) * 64 + t], mexp(h - mix, sd),
                       (z * __fdiv_rn(1.f, total)) * mexp(l - mix, sd));
}
extern "C" int vision(int B, const float *Q, const float *K, const float *V,
                      float *Z, const float *tab, const int *ld,
                      const signed char *sd, mcStream_t stream) {
  vision257<<<B * 257, 64, 0, stream>>>(Q, K, V, Z, tab, ld, sd);
  return int(mcGetLastError());
}

// TransPixar uses BF16 probabilities and adds one to the keys before limit.
__device__ inline float bfround(float x) {
  unsigned i = __float_as_int(x);
  return __int_as_float((i + 32767 + ((i >> 16) & 1)) & 0xffff0000);
}
__device__ inline float part(const float *a, int t) {
  float s = 0;
  for (int u = 0; u < 8; u++) s += a[(u / 2) * 8 + t * 2 + u % 2];
  return s;
}
__device__ inline float den(float d, const float *s) {
  for (int i = 0; i < 8; i += 4) d += (s[i] + s[i + 1]) + (s[i + 2] + s[i + 3]);
  return d;
}
__global__ void rgba(int R, int M, int limit, const float *Q, const float *K,
                     const float *V, float *Z, const float *tab) {
  constexpr float log2e = 1.4426950408889634f;
  int r = blockIdx.x, b = r / R, t = threadIdx.x;
  __shared__ float a[64], red[64], s[8];
  float z = 0, ma = -INFINITY, d = 0;
  for (int j = 0; j < M; j += 64) {
    float x =
        qk(Q + r * 64, K + b * M * 64, M, j + t) * .125f + float(j + t < limit);
    red[t] = x;
    __syncthreads();
    for (int w = 32; w; w >>= 1) {
      if (t < w) red[t] = fmaxf(red[t], red[t + w]);
      __syncthreads();
    }
    float old = ma;
    ma = fmaxf(ma, red[0]);
    float alpha = ex(old * log2e - ma * log2e, tab);
    a[t] = x = ex(x * log2e - ma * log2e, tab);
    __syncthreads();
    if (t < 8) s[t] = part(a + 32 * (t >> 2), t & 3);
    __syncthreads();
    d = den(d * alpha, s);
    a[t] = bfround(x);
    __syncthreads();
    z = pv<64>(z * alpha, a, V + (b * M + j) * 64, M - j, t);
    __syncthreads();
  }
  Z[r * 64 + t] = z * __fdiv_rn(1.f, d);
}
extern "C" int rgba_attention(int B, int R, int M, int limit, const float *Q,
                              const float *K, const float *V, float *Z,
                              const float *tab, mcStream_t stream) {
  rgba<<<B * R, 64, 0, stream>>>(R, M, limit, Q, K, V, Z, tab);
  return int(mcGetLastError());
}
