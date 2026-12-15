#include <mcr/mc_runtime.h>
#include <stdint.h>

// Round to nearest BF16, breaking ties toward the even mantissa.
__device__ __forceinline__ unsigned bf(float value) {
    union {
        float f;
        unsigned u;
    } bits;
    bits.f = value;
    return (bits.u + 0x7fffu + ((bits.u >> 16) & 1u)) >> 16;
}

__global__ void nf4_read(const unsigned char *packed, const float *scale,
                         const float *map, unsigned *out, int n) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < n) {
        // Each 64-weight NF4 block occupies 32 bytes and shares one scale.
        int q = packed[idx];
        float a = scale[idx >> 5];
        out[idx] = bf(map[q >> 4] * a) | (bf(map[q & 15] * a) << 16);
    }
}

extern "C" int read_nf4(const unsigned char *packed, const float *scale,
                        const float *map, unsigned *out, int n, void *stream) {
    nf4_read<<<(n + 255) / 256, 256, 0, (mcStream_t)stream>>>(packed, scale, map, out, n);
    return (int)mcGetLastError();
}
