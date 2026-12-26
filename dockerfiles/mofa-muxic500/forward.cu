#include <ATen/ATen.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAException.h>
#include <cuda_runtime.h>
#include <cassert>

struct Layout {
    int64_t size[4];
    int64_t stride[4];
};

Layout layout(const at::Tensor& tensor) {
    Layout result;
    for (int i = 0; i < 4; ++i) {
        result.size[i] = tensor.size(i);
        result.stride[i] = tensor.stride(i);
    }
    return result;
}

// The upstream CuPy kernel substitutes dimensions and strides at runtime.
#define SIZE_0(t) t##_meta.size[0]
#define SIZE_1(t) t##_meta.size[1]
#define SIZE_2(t) t##_meta.size[2]
#define SIZE_3(t) t##_meta.size[3]
#define OFFSET_4(t, n, c, y, x) ((n)*t##_meta.stride[0] + (c)*t##_meta.stride[1] + (y)*t##_meta.stride[2] + (x)*t##_meta.stride[3])
#define VALUE_4(t, n, c, y, x) t[OFFSET_4(t, n, c, y, x)]
#include "softsplat.cuh"

void forward(at::Tensor input, at::Tensor flow, at::Tensor output) {
    c10::cuda::CUDAGuard guard(input.device());
    const int n = output.numel();
    AT_DISPATCH_FLOATING_TYPES(input.scalar_type(), "softsplat", [&] {
        softsplat_out<scalar_t><<<(n + 511) / 512, 512, 0, at::cuda::getCurrentCUDAStream()>>>(
            n, layout(input), layout(flow), layout(output), input.data_ptr<scalar_t>(),
            flow.data_ptr<scalar_t>(), output.data_ptr<scalar_t>());
    });
    C10_CUDA_KERNEL_LAUNCH_CHECK();
}
