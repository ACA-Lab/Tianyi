#include <mc_runtime.h>
#include <stdint.h>
typedef unsigned short bf;
__device__ inline float asf(unsigned x) { return __builtin_bit_cast(float, x); }
__device__ inline unsigned asi(float x) {
  return __builtin_bit_cast(unsigned, x);
}
__device__ inline float loadbf(bf x) { return asf(unsigned(x) << 16); }
__device__ inline bf roundbf(float x) {
  unsigned a = asi(x);
  return (a + 32767 + ((a >> 16) & 1)) >> 16;
}
__device__ inline float trunc24(int a) {
  unsigned u = a < 0 ? -a : a;
  int drop = (u >= 16777216) + (u >= 33554432) + (u >= 67108864) +
             (u >= 134217728) + (u >= 268435456) + (u >= 536870912) +
             (u >= 1073741824);
  int v = int((u >> drop) << drop);
  return a < 0 ? -float(v) : float(v);
}
// Keep the eight BF16 products on a shared exponent before truncating.
__device__ inline float dot(const bf *a, const bf *b, int k, int stride = 1,
                            float acc = 0.f) {
  for (int j = 0; j < k; j += 8) {
    int t = k == 2016 ? (j < 32 ? k - 32 + j : j - 32) : j;
    float p[8], mx = fmaxf(fabsf(acc), 0x1p-80f);
#pragma unroll
    for (int i = 0; i < 8; i++) {
      float x = loadbf(a[t + i]), y = loadbf(b[(t + i) * stride]);
      p[i] = x * y;
      mx = fmaxf(mx, asf(asi(x) & 0x7f800000u) * asf(asi(y) & 0x7f800000u));
    }
    unsigned expo = asi(mx) & 0x7f800000u;
    float scale = asf(((254u + 24u) << 23) - expo),
          step = asf(expo - (24u << 23));
    int z = int(acc * scale);
#pragma unroll
    for (int i = 0; i < 8; i++) z += int(p[i] * scale);
    acc = trunc24(z) * step;
  }
  return acc;
}
__device__ inline float ex(float v, const signed char *table) {
  if (v < -125.0f) return 0;
  float z = float(exp2(double(v)));
  if (v > -0x1p-26f) return z;
  return asf(asi(z) + int(table[asi(-v) - (101u << 23)]));
}
__global__ void attention_rows(int heads, int nq, int nk, const bf *q,
                               const bf *k, const bf *v,
                               const unsigned char *mask,
                               const signed char *table, bf *out) {
  int row = blockIdx.x, h = row / nq, tx = threadIdx.x;
  const int base = h * nk;
  const float scale = 1.4426950408889634f;
  float top = -1e30f, den = 0.0f, value = 0.0f;
  __shared__ float score[128], sum[16];
  __shared__ bf prob[128];
  for (int t = 0; t < nk; t += 128) {
    int col = t + tx;
    bool active = mask[(h / heads) * nk + col];
    float d = active ? dot(q + row * 72, k + (base + col) * 72, 72, 1, 0.0f) *
                           0.11785113019775792f
                     : -1e30f;
    score[tx] = d;
    __syncthreads();
    for (int i = 64; i > 0; i >>= 1) {
      if (tx < i) score[tx] = fmaxf(score[tx], score[tx + i]);
      __syncthreads();
    }
    float m = fmaxf(top, score[0]);
    float r = t ? ex(top * scale - m * scale, table) : 0.0f;
    float p = active ? ex(d * scale - m * scale, table) : 0.0f;
    __syncthreads();
    score[tx] = p;
    prob[tx] = roundbf(p);
    __syncthreads();
    if (tx < 16) {
      int off = (tx / 4) * 32 + (tx % 4) * 2;
      float a = score[off];
#pragma unroll
      for (int i = 1; i < 8; i++) a += score[off + (i / 2) * 8 + i % 2];
      sum[tx] = a;
    }
    if (tx < 72)
      value = dot(prob, v + (base + t) * 72 + tx, 128, 72, value * r);
    __syncthreads();
    den = den * r;
#pragma unroll
    for (int i = 0; i < 16; i += 4)
      den += (sum[i] + sum[i + 1]) + (sum[i + 2] + sum[i + 3]);
    top = m;
    __syncthreads();
  }
  if (tx < 72) out[row * 72 + tx] = roundbf(value * float(1.0 / double(den)));
}
extern "C" int attention(int b, int h, int nq, int nk, const bf *q, const bf *k,
                         const bf *v, const unsigned char *mask,
                         const signed char *table, bf *out, void *stream) {
  attention_rows<<<b * h * nq, 128, 0, (mcStream_t)stream>>>(h, nq, nk, q, k, v,
                                                             mask, table, out);
  return int(mcGetLastError());
}

// Patch projection selects its scale from the rounded products.
__device__ inline float patch_dot(const bf *a, const bf *b, int k) {
  float acc = 0.0f;
  for (int j = 0; j < k; j += 8) {
    int t = k == 2016 ? (j < 32 ? k - 32 + j : j - 32) : j;
    float p[8], mx = fmaxf(fabsf(acc), 0x1p-47f);
#pragma unroll
    for (int i = 0; i < 8; i++) {
      float x = loadbf(a[t + i]), y = loadbf(b[t + i]);
      p[i] = x * y;
      mx = fmaxf(mx, fabsf(p[i]));
    }
    unsigned expo = asi(mx) & 0x7f800000u;
    float scale = asf(((254u + 24u) << 23) - expo),
          step = asf(expo - (24u << 23));
    int z = int(acc * scale);
#pragma unroll
    for (int i = 0; i < 8; i++) z += int(p[i] * scale);
    acc = trunc24(z) * step;
  }
  return acc;
}
__global__ void embed(const bf *x, const bf *weight, const bf *bias, bf *y) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  int r = i / 2016, c = i % 2016;
  float z = patch_dot(x + r * 128, weight + c * 128, 128);
  y[i] = roundbf(loadbf(roundbf(z)) + loadbf(bias[c]));
}
extern "C" int embed_patches(const bf *x, const bf *weight, const bf *bias,
                             bf *y, void *stream) {
  embed<<<4096 * 2016 / 128, 128, 0, (mcStream_t)stream>>>(x, weight, bias, y);
  return int(mcGetLastError());
}

__global__ void project_rows(const bf *x, const bf *w, const bf *bias, bf *y,
                             int m, int k, int n, int split) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= m * n) return;
  int c = i % n;
  float z = dot(x + (i / n) * k, w + c * k, k);
  if (split) z = loadbf(roundbf(z));
  y[i] = roundbf(z + loadbf(bias[c]));
}
extern "C" int project(const bf *x, const bf *w, const bf *bias, bf *y, int m,
                       int k, int n, int split, void *stream) {
  if (m < 1 || k % 8 || n % 16) return -1;
  project_rows<<<(m * n + 127) / 128, 128, 0, (mcStream_t)stream>>>(
      x, w, bias, y, m, k, n, split);
  return int(mcGetLastError());
}

__global__ void multiply_rows(const bf *x, const bf *w, float *y, int m, int k,
                              int n) {
  int j = blockIdx.x * blockDim.x + threadIdx.x;
  if (j < m * n)
    y[blockIdx.y * m * n + j] = dot(x + (blockIdx.y * m + j / n) * k,
                                    w + (blockIdx.y * n + j % n) * k, k);
}
extern "C" int multiply(const bf *x, const bf *w, float *y, int batch, int m,
                        int k, int n, void *stream) {
  if (m < 1 || batch < 1 || k % 8 || n % 16 || k == 2016) return -1;
  multiply_rows<<<dim3((m * n + 127) / 128, batch), 128, 0,
                  (mcStream_t)stream>>>(x, w, y, m, k, n);
  return int(mcGetLastError());
}

__global__ void accumulate_rows(const bf *x, const bf *w, float *y, int m,
                                int k, int n) {
  int j = blockIdx.x * blockDim.x + threadIdx.x;
  if (j < m * n)
    y[blockIdx.y * m * n + j] =
        dot(x + (blockIdx.y * m + j / n) * k, w + (blockIdx.y * n + j % n) * k,
            k, 1, y[blockIdx.y * m * n + j]);
}
extern "C" int accumulate(const bf *x, const bf *w, float *y, int batch, int m,
                          int k, int n, void *stream) {
  if (m < 1 || batch < 1 || k % 8 || n % 16 || k == 2016) return -1;
  accumulate_rows<<<dim3((m * n + 127) / 128, batch), 128, 0,
                    (mcStream_t)stream>>>(x, w, y, m, k, n);
  return int(mcGetLastError());
}
