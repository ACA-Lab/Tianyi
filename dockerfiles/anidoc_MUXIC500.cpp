#include <math.h>
#include <mc_runtime.h>

// The two feature extractors accumulate their first convolution in CHW order.
template<int channels, int size>
__global__ void features(const float* x, const float* w, float* y, int height, int width) {
    int index = blockIdx.x * blockDim.x + threadIdx.x;
    if (index >= 64 * height * width) return;
    int filter = index / (height * width);
    int row = index / width % height;
    int col = index % width;
    float sum = 0.0f;
    for (int c = 0; c < channels; ++c) {
        for (int i = 0; i < size; ++i) {
            for (int j = 0; j < size; ++j) {
                int pixel = (c * (height + size - 1) + row + i) * (width + size - 1) + col + j;
                int weight = ((filter * channels + c) * size + i) * size + j;
                sum = fmaf(x[pixel], w[weight], sum);
            }
        }
    }
    y[index] = sum;
}

extern "C" int first_conv(float* x, float* w, float* y, int channels, int h, int width, mcStream_t stream) {
    int blocks = (64 * h * width + 255) / 256;
    if (channels == 1)
        features<1, 3><<<blocks, 256, 0, stream>>>(x, w, y, h, width);
    else
        features<3, 7><<<blocks, 256, 0, stream>>>(x, w, y, h, width);
    return mcGetLastError();
}

__global__ void correlate(const float* tracks, const float* maps, float* y,
                          int points, int area, int count) {
    int index = blockIdx.x * blockDim.x + threadIdx.x;
    if (index >= count) return;
    auto track = tracks + (index / area) * 128;
    auto pixel = maps + (index / (area * points)) * 128 * area + index % area;
    float sum = 0.0f;
    #pragma unroll 8
    for (int i = 0; i < 128; ++i)
        sum = fmaf(track[i], pixel[i * area], sum);
    y[index] = sum * (1.0f / 11.313708498984761f);  // 1 / sqrt(128)
}

extern "C" int correlation(float* x, float* w, float* y, int points, int area, int count, mcStream_t stream) {
    correlate<<<(count + 255) / 256, 256, 0, stream>>>(x, w, y, points, area, count);
    return mcGetLastError();
}

// Preserve the reduction order of the tracker projections before adding bias.
template<bool four_lanes>
__global__ void project(const float* x, const float* w, const float* bias, float* y, int m, int n, int k) {
    __shared__ float inputs[16][33], weights[16][33];
    int tx = threadIdx.x, ty = threadIdx.y;
    int row = blockIdx.y * 16 + ty;
    int col = blockIdx.x * 16 + tx;
    int filter = blockIdx.x * 16 + ty;
    float sums[4] = {};
    for (int offset = 0; offset < k; offset += 32) {
        for (int j = tx; j < 32; j += 16) {
            int i = offset + j;
            inputs[ty][j] = row < m && i < k ? x[row * k + i] : 0;
            weights[ty][j] = filter < n && i < k ? w[filter * k + i] : 0;
        }
        __syncthreads();
        #pragma unroll
        for (int j = 0; j < 32; ++j) {
            int lane = four_lanes ? j / 8 : 0;
            sums[lane] = fmaf(inputs[ty][j], weights[tx][j], sums[lane]);
        }
        __syncthreads();
    }
    if (row < m && col < n)
        y[row * n + col] = ((sums[0] + sums[1]) + (sums[2] + sums[3])) + bias[col];
}

extern "C" int projection(float* x, float* w, float* bias, float* y,
                          int m, int n, int k, int four_lanes, mcStream_t stream) {
    dim3 grid((n + 15) / 16, (m + 15) / 16), block(16, 16);
    if (four_lanes)
        project<true><<<grid, block, 0, stream>>>(x, w, bias, y, m, n, k);
    else
        project<false><<<grid, block, 0, stream>>>(x, w, bias, y, m, n, k);
    return mcGetLastError();
}
