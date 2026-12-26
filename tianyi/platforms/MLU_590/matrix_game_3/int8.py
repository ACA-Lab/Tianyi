"""Signed INT8 projections for the Matrix-Game DiT on MLU590."""

import torch
import triton
import triton.language as tl


@triton.jit
def integer_gemm(
    A,
    W,
    C,
    N: tl.constexpr,
    K: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_K: tl.constexpr,
):
    row = tl.program_id(0)
    cols = tl.program_id(1) * BLOCK_N + tl.arange(0, BLOCK_N)
    lanes = tl.arange(0, BLOCK_K)
    accum = tl.zeros((BLOCK_N,), dtype=tl.int32)
    for block in range(tl.cdiv(K, BLOCK_K)):
        k = block * BLOCK_K + lanes
        a = tl.load(A + row * K + k, k < K, other=0).to(tl.int32)
        w = tl.load(
            W + cols[:, None] * K + k[None, :],
            (cols[:, None] < N) & (k[None, :] < K),
            other=0,
        ).to(tl.int32)
        accum += tl.sum(w * a[None, :], axis=1)
    tl.store(C + row * N + cols, accum, cols < N)


def project_int8(activation, weight, activation_scale, weight_scale):
    m, k = activation.shape
    n, weight_k = weight.shape
    if k != weight_k or not activation.is_contiguous() or not weight.is_contiguous():
        raise ValueError("Expected contiguous [M, K] activations and [N, K] weights")
    if activation.dtype != torch.int8 or weight.dtype != torch.int8:
        raise TypeError("Matrix-Game requires signed INT8 operands")
    if activation_scale.dtype != torch.float32 or weight_scale.dtype != torch.bfloat16:
        raise TypeError("Expected FP32 activation scales and BF16 weight scales")

    accum = torch.empty((m, n), dtype=torch.int32, device=activation.device)
    integer_gemm[(m, triton.cdiv(n, 16))](
        activation, weight, accum, n, k, 16, 256, num_warps=4
    )
    # Round to BF16 before the author's Int8Linear adds its bias.
    scaled = (accum.float() * activation_scale[:, None]) * weight_scale[None, :]
    return scaled.to(torch.bfloat16)
