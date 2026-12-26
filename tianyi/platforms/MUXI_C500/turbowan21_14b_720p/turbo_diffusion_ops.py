"""Blockwise INT8 projections for the 720p TurboWan transformer."""

import torch
import torch.nn.functional as F
import triton
import triton.language as tl


def quantize(x):
    rows, width = x.shape
    padded = F.pad(x, (0, 0, 0, -rows % 128))
    blocks = padded.view(-1, 128, width // 128, 128).float()
    peak = blocks.abs().amax(dim=(1, 3)).clamp_min_(1e-8)
    scale = torch.full_like(peak, 128.0) / peak
    values = blocks.mul_(scale[:, None, :, None]).round_().clamp_(-128, 127)
    return values.to(torch.int8).view(-1, width)[:rows], peak / 128.0


@triton.jit
def _gemm(x, sx, w, sw, output, rows, width: tl.constexpr, depth: tl.constexpr):
    i, j = tl.program_id(0), tl.program_id(1)
    m = i * 64 + tl.arange(0, 64)
    n = j * 64 + tl.arange(0, 64)
    acc = tl.zeros((64, 64), tl.float32)
    for block in range(depth // 128):
        k = block * 128 + tl.arange(0, 128)
        inputs = tl.load(
            x + m[:, None] * depth + k[None, :], mask=m[:, None] < rows, other=0
        )
        weights = tl.load(w + n[:, None] * depth + k[None, :])
        partial = tl.dot(inputs, tl.trans(weights), out_dtype=tl.int32)
        # Each pair of adjacent tiles shares a 128-row quantization scale.
        x_scale = tl.load(sx + (i // 2) * (depth // 128) + block)
        w_scale = tl.load(sw + (j // 2) * (depth // 128) + block)
        acc += partial.to(tl.float32) * (x_scale * w_scale)
    tl.store(output + m[:, None] * width + n[None, :], acc, mask=m[:, None] < rows)


def gemm_cuda(x, sx, w, sw, output):
    rows, depth = x.shape
    width = w.shape[0]
    grid = (triton.cdiv(rows, 64), width // 64)
    _gemm[grid](x, sx, w, sw, output, rows, width, depth, num_warps=4, num_stages=1)
