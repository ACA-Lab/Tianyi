"""Run Matrix-Game's quantized linear layers with the MetaX INT8 kernel."""

import torch


def int8_quantize_triton(x):
    x = x.float()
    peak = x.abs().amax(dim=-1, keepdim=True)
    scale = torch.where(peak > 0, 127.0 / peak, 1.0)
    return (x * scale).to(torch.int8), scale.reciprocal().squeeze(-1)


def int8_gemm_triton(a, b, a_scales, b_scales, *, output_dtype):
    accum = torch._int_mm(a, b.t()).float()
    return (accum * a_scales[:, None] * b_scales[None, :]).to(output_dtype)
