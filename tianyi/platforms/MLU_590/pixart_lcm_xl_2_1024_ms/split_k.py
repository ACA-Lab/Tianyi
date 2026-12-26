"""Preserve the FP16 partial-result boundaries of the PixArt projections."""

from functools import partial

import torch
import triton
import triton.language as tl

# (Input shape, weight shape) -> (partition count, partition K, serial reduction).
ROUTES = {
    ((2, 256), (384, 256)): (4, 64, False),
    ((2, 384), (384, 384)): (3, 128, False),
    ((1, 120, 4096), (1152, 4096)): (2, 2048, True),
    ((1, 4096, 1152), (1152, 1152)): (2, 576, True),
    ((1, 4096, 1152), (4608, 1152)): (2, 576, True),
    ((1, 4096, 4608), (1152, 4608)): (3, 1536, True),
}


@triton.jit
def _split_k(
    X,
    W,
    B,
    Y,
    M: tl.constexpr,
    N: tl.constexpr,
    K: tl.constexpr,
    PART: tl.constexpr,
    COUNT: tl.constexpr,
    SERIAL: tl.constexpr,
    BM: tl.constexpr = 32,
    BN: tl.constexpr = 64,
    BK: tl.constexpr = 32,
):
    row = tl.program_id(0) * BM + tl.arange(0, BM)
    col = tl.program_id(1) * BN + tl.arange(0, BN)
    inner = tl.arange(0, BK)
    valid = (row[:, None] < M) & (col[None, :] < N)
    bias = tl.load(B + col, col < N, 0).to(tl.float32)
    accumulator = tl.zeros((BM, BN), tl.float32)
    for part in tl.static_range(COUNT):
        dot = tl.zeros((BM, BN), tl.float32)
        for block in range(tl.cdiv(PART, BK)):
            k = part * PART + block * BK + inner
            valid_k = (k < K) & (k < (part + 1) * PART)
            x = tl.load(
                X + row[:, None] * K + k[None, :],
                (row[:, None] < M) & valid_k[None, :],
                0,
            )
            w = tl.load(
                W + col[None, :] * K + k[:, None],
                (col[None, :] < N) & valid_k[:, None],
                0,
            )
            dot = tl.dot(x, w, dot, out_dtype=tl.float32)
        if SERIAL:
            if part == COUNT - 1:
                dot = dot + bias[None, :]
            if part > 0:
                dot = dot + accumulator
            stored = dot.to(tl.float16, fp_downcast_rounding="rtne")
            accumulator = stored.to(tl.float32)
        else:
            stored = dot.to(tl.float16, fp_downcast_rounding="rtne")
            if part == 0:
                accumulator = stored.to(tl.float32)
            else:
                accumulator = accumulator + stored.to(tl.float32)
    if not SERIAL:
        accumulator = (
            accumulator.to(tl.float16, fp_downcast_rounding="rtne").to(tl.float32)
            + bias[None, :]
        )
    tl.store(
        Y + row[:, None] * N + col[None, :],
        accumulator.to(tl.float16, fp_downcast_rounding="rtne"),
        valid,
    )


def _forward(module, original, value):
    route = ROUTES.get((tuple(value.shape), tuple(module.weight.shape)))
    if route is None:
        return original(value)
    count, partition, serial = route
    rows = value.numel() // value.shape[-1]
    channels, features = module.weight.shape
    output = value.new_empty((*value.shape[:-1], channels))
    _split_k[(triton.cdiv(rows, 32), triton.cdiv(channels, 64))](
        value,
        module.weight,
        module.bias,
        output,
        rows,
        channels,
        features,
        partition,
        count,
        serial,
        num_warps=4,
        num_stages=1,
        enable_fp_fusion=False,
    )
    return output


def use_split_k(transformer):
    weights = {weight for _, weight in ROUTES}
    for module in transformer.modules():
        if (
            type(module) is torch.nn.Linear
            and module.bias is not None
            and tuple(module.weight.shape) in weights
        ):
            module.forward = partial(_forward, module, module.forward)
