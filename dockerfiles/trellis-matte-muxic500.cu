#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <stdexcept>

namespace {
constexpr int channels = 240;
constexpr int pixels = 1024 * 1024;
constexpr int tile = 65536;

void check(cudaError_t status) {
    if (status != cudaSuccess) {
        throw std::runtime_error(cudaGetErrorString(status));
    }
}

// BiRefNet's last 1x1 convolution rounds the im2col input to half.
__global__ void matte(const float *x, const float *weight, float bias, float *out) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    float sum = 0;
    for (int c = 0; c < channels; ++c) {
        float value = __half2float(__float2half_rn(x[c * tile + i]));
        sum = fmaf(value, weight[c], sum);
    }
    out[i] = sum + bias;
}
}  // namespace

void trellis_matte(const float *x, const float *weight, float bias, float *out) {
    float *buffer;
    check(cudaMalloc(reinterpret_cast<void **>(&buffer), ((channels + 1) * tile + channels) * sizeof(float)));
    float *y = buffer + channels * tile;
    float *w = y + tile;
    check(cudaMemcpy(w, weight, channels * sizeof(float), cudaMemcpyHostToDevice));
    for (int i = 0; i < pixels; i += tile) {
        check(cudaMemcpy2D(buffer, tile * sizeof(float), x + i, pixels * sizeof(float),
                           tile * sizeof(float), channels, cudaMemcpyHostToDevice));
        matte<<<tile / 256, 256>>>(buffer, w, bias, y);
        check(cudaGetLastError());
        check(cudaMemcpy(out + i, y, tile * sizeof(float), cudaMemcpyDeviceToHost));
    }
    check(cudaFree(buffer));
}
