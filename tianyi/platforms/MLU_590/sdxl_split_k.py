"""Apply the archived FP16 Split-K epilogues to supported SDXL projections."""

from math import ceil

import triton
import triton.language as tl
from torch.nn import functional as F

# Flattened rows, input channels, output channels, and bias presence.
PARTITIONS = {
    (77, 768, 768, True): 3,
    (77, 3072, 768, True): 7,
    (77, 5120, 1280, True): 3,
    (2, 320, 1280, True): 3,
    (154, 2048, 640, False): 7,
}


@triton.jit
def _serial_ff1(
    X,
    W,
    B,
    Y,
    M: tl.constexpr,
    N: tl.constexpr,
    K: tl.constexpr,
    PART: tl.constexpr,
    EXPLICIT_RTNE: tl.constexpr,
    BM: tl.constexpr = 64,
    BN: tl.constexpr = 64,
    BK: tl.constexpr = 32,
):
    row = tl.program_id(0) * BM + tl.arange(0, BM)
    col = tl.program_id(1) * BN + tl.arange(0, BN)
    inner = tl.arange(0, BK)
    first = tl.zeros((BM, BN), tl.float32)
    for block in range(PART // BK):
        k = block * BK + inner
        x = tl.load(X + row[:, None] * K + k[None, :], row[:, None] < M, 0)
        w = tl.load(W + col[None, :] * K + k[:, None], col[None, :] < N, 0)
        first = tl.dot(x, w, first, out_dtype=tl.float32)
    if EXPLICIT_RTNE:
        stored = first.to(tl.float16, fp_downcast_rounding="rtne").to(tl.float32)
    else:
        stored = first.to(tl.float16).to(tl.float32)
    second = tl.zeros((BM, BN), tl.float32)
    for block in range(PART // BK):
        k = PART + block * BK + inner
        x = tl.load(X + row[:, None] * K + k[None, :], row[:, None] < M, 0)
        w = tl.load(W + col[None, :] * K + k[:, None], col[None, :] < N, 0)
        second = tl.dot(x, w, second, out_dtype=tl.float32)
    bias = tl.load(B + col, col < N, 0).to(tl.float32)
    result = (second + bias[None, :]) + stored
    if EXPLICIT_RTNE:
        result = result.to(tl.float16, fp_downcast_rounding="rtne")
    else:
        result = result.to(tl.float16)
    tl.store(
        Y + row[:, None] * N + col[None, :],
        result,
        (row[:, None] < M) & (col[None, :] < N),
    )


def split_k_linear(module, value, *, feed_forward, explicit_rtne=False):
    inputs = value.shape[-1]
    key = (
        value.numel() // inputs,
        inputs,
        module.out_features,
        module.bias is not None,
    )
    if feed_forward and key == (512, 1280, 10240, True):
        result = value.new_empty((*value.shape[:-1], module.out_features))
        _serial_ff1[(8, 160)](
            value.contiguous(),
            module.weight.contiguous(),
            module.bias.contiguous(),
            result,
            512,
            10240,
            1280,
            640,
            explicit_rtne,
            num_warps=4,
            num_stages=1,
            enable_fp_fusion=False,
        )
        return result
    if partitions := PARTITIONS.get(key):
        block = ceil(inputs / partitions / 64) * 64
        parts = [
            F.linear(
                value[..., start : start + block],
                module.weight[:, start : start + block],
            )
            for start in range(0, inputs, block)
        ]
        result = parts[0].float()
        for item in parts[1:]:
            result = result + item.float()
        result = result.half()
        if module.bias is not None:
            result = result + module.bias
        return result
    return None
