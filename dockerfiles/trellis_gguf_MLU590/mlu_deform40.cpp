// MLU replacement of the upstream CUDA modulated deformable convolution.
// Host input/output follows upstream ABI; sampling and matrix multiply run on MLU.
#include <ATen/ATen.h>
#include <c10/core/Device.h>
#include <cstring>
#include <cstdio>
#include <vector>
#include <stdexcept>
namespace trellis {
void deform_conv2d_mlu(const float *x, int Cin, int H, int W, const float *offset, const float *mask,
                       const float *weight, const float *bias, int Cout, int K, float *out, int gpu) {
    if (gpu != 0 || Cin <= 0 || H <= 0 || W <= 0 || Cout <= 0 || K <= 0 || K % 2 != 1)
        throw std::runtime_error("invalid MLU deform convolution arguments");
    std::fprintf(stderr, "BIREF_MLU_DEFORM cin=%d cout=%d h=%d w=%d k=%d\n", Cin, Cout, H, W, K);
    auto cpu = at::TensorOptions().dtype(at::kFloat).device(at::kCPU);
    auto mlu = at::TensorOptions().dtype(at::kFloat).device(c10::Device(c10::DeviceType::PrivateUse1, 0));
    auto X = at::from_blob((void *)x, {1, Cin, H, W}, cpu).to(mlu);
    auto O = at::from_blob((void *)offset, {1, 2 * K * K, H, W}, cpu).to(mlu);
    auto M = at::from_blob((void *)mask, {1, K * K, H, W}, cpu).to(mlu);
    auto Wt = at::from_blob((void *)weight, {Cout, Cin, K, K}, cpu).to(mlu);
    auto ys = at::arange(H, mlu).reshape({1, H, 1});
    auto xs = at::arange(W, mlu).reshape({1, 1, W});
    std::vector<at::Tensor> taps;
    taps.reserve(K * K);
    for (int ky = 0; ky < K; ky++)
        for (int kx = 0; kx < K; kx++) {
            int t = ky * K + kx;
            auto gy = (ys + (ky - K / 2) + O.select(1, 2 * t) + .5f) * (2.f / H) - 1.f;
            auto gx = (xs + (kx - K / 2) + O.select(1, 2 * t + 1) + .5f) * (2.f / W) - 1.f;
            auto grid = at::stack({gx, gy}, -1);
            auto sample = at::grid_sampler_2d(X, grid, 0, 0, false);
            taps.push_back(sample * M.select(1, t).unsqueeze(1));
        }
    auto columns = at::stack(taps, 2).reshape({Cin * K * K, H * W});
    auto y = at::matmul(Wt.reshape({Cout, Cin * K * K}), columns);
    if (bias)
        y = y + at::from_blob((void *)bias, {Cout, 1}, cpu).to(mlu);
    auto host = y.contiguous().to(at::kCPU);
    std::memcpy(out, host.data_ptr<float>(), size_t(Cout) * H * W * sizeof(float));
}
} // namespace trellis
