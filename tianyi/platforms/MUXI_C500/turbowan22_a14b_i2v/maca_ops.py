"""MACA kernels for the quantized TurboWan experts."""

import torch
import torch.nn.functional as F
import triton
import triton.language as tl


def quantize(x):
    rows, width = x.shape
    padded = F.pad(x.float(), (0, 0, 0, -rows % 128))
    blocks = padded.view(-1, 128, width // 128, 128)
    peak = blocks.abs().amax(dim=(1, 3)).clamp_min(1e-8)
    scaled = blocks * (128.0 / peak)[:, None, :, None]
    values = scaled.round().clamp_(-128, 127).to(torch.int8)
    return values.view(-1, width)[:rows].contiguous(), peak / 128.0


@triton.jit
def _gemm(
    inputs,
    scales,
    weights,
    weight_scales,
    output,
    rows,
    width: tl.constexpr,
    depth: tl.constexpr,
):
    i = tl.program_id(0)
    j = tl.program_id(1)
    m = i * 64 + tl.arange(0, 64)
    n = j * 64 + tl.arange(0, 64)
    acc = tl.zeros((64, 64), tl.float32)
    for block in range(0, depth // 128):
        k = block * 128 + tl.arange(0, 128)
        x = tl.load(
            inputs + m[:, None] * depth + k[None, :], mask=m[:, None] < rows, other=0
        )
        w = tl.load(
            weights + n[:, None] * depth + k[None, :], mask=n[:, None] < width, other=0
        )
        sx = tl.load(scales + (i // 2) * (depth // 128) + block)
        sw = tl.load(weight_scales + (j // 2) * (depth // 128) + block)
        # BF16 represents every INT8 value exactly. Each 128-term sum fits in FP32.
        dot = tl.dot(
            x.to(tl.bfloat16), tl.trans(w.to(tl.bfloat16)), out_dtype=tl.float32
        )
        acc += dot * (sx * sw)
    tl.store(
        output + m[:, None] * width + n[None, :],
        acc,
        mask=(m[:, None] < rows) & (n[None, :] < width),
    )


def gemm(inputs, scales, weights, weight_scales, output):
    rows, depth = inputs.shape
    width = weights.shape[0]
    grid = (triton.cdiv(rows, 64), triton.cdiv(width, 64))
    _gemm[grid](
        inputs,
        scales,
        weights,
        weight_scales,
        output,
        rows,
        width,
        depth,
        num_warps=4,
        num_stages=1,
    )


def project(layer, x):
    rows = x.flatten(0, -2)
    output = x.new_empty((len(rows), layer.out_features))
    allow_tf32 = torch.backends.cuda.matmul.allow_tf32
    torch.backends.cuda.matmul.allow_tf32 = False
    try:
        with torch.autocast("cuda", enabled=False):
            weight, bias = layer.weight.float(), layer.bias.float()
            for start in range(0, len(rows), 4096):
                projected = F.linear(rows[start : start + 4096].float(), weight, bias)
                # Round to nearest even before narrowing the patch embeddings to BF16.
                bits = projected.contiguous().view(torch.int32)
                rounded = (bits + 32767 + ((bits >> 16) & 1)) >> 16
                output[start : start + len(projected)] = rounded.to(torch.int16).view(
                    torch.bfloat16
                )
    finally:
        torch.backends.cuda.matmul.allow_tf32 = allow_tf32
    return output.view(*x.shape[:-1], layer.out_features)
