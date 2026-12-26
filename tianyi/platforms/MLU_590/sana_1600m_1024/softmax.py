"""Accumulate Gemma 2 attention in 128-key tiles with one final normalization."""

import torch
from torch.nn import functional as F

from . import kernels, tables


def batch_product(x, weight):
    _, heads, rows, inner = x.shape
    width = weight.size(-1)
    m = (rows + 31) // 32 * 32
    n = (width + 63) // 64 * 64
    k = (inner + 7) // 8 * 8
    left = F.pad(x, (0, k - inner, 0, m - rows)).transpose(-1, -2).contiguous()
    right = F.pad(weight, (0, n - width, 0, k - inner)).contiguous()
    out = x.new_empty((1, heads, m, n), dtype=torch.float32)
    return kernels.multiply(left, right, out)[:, :, :rows, :width]


def adjust(table, x, index):
    # Each boundary is the smallest input that rounds up to the next output.
    last = table.numel()

    def lookup(i):
        return table.index_select(0, i.clamp(0, last - 1).flatten().long()).view_as(i)

    below = (index > 0) & (x < lookup(index - 1))
    above = (index < last) & (x >= lookup(index))
    return index + above.int() - below.int()


def exp_bf(x, values):
    bits = values.bfloat16().float().contiguous().view(torch.int32) >> 16
    index = adjust(tables.load("expbf", x.device), x, bits)
    return (index << 16).contiguous().view(torch.float32).bfloat16()


def exp32(x):
    values = x.clamp(-126, 0)
    exponent = torch.ceil(values)
    fraction = values - exponent
    index = torch.exp2(fraction).contiguous().view(torch.int32) - 0x3F000000
    table = tables.load("exp32", x.device)
    for _ in range(3):
        index = adjust(table, fraction, index)
    mantissa = (index + 0x3F000000).contiguous().view(torch.float32)
    scale = ((exponent.int() + 127) << 23).contiguous().view(torch.float32)
    return torch.where(x < -126, torch.exp2(x), mantissa * scale)


def fold(total, weights):
    lanes = F.pad(weights, (0, 128 - weights.size(-1))).view(
        *weights.shape[:-1], 4, 4, 4, 2
    )
    values = sum(lanes.transpose(-2, -3).flatten(-2).unbind(-1))
    a, b, c, d = values.unbind(-1)
    for group in ((a + b) + (c + d)).split(1, -1):
        total = total + group
    return total


def online_add(acc, ratio, update):
    # Recover the product and sum errors separately on hardware without fused addition.
    def high(x):
        return (x.contiguous().view(torch.int32) & -4096).view(torch.float32)

    x, y = high(ratio), high(acc)
    lo_x, lo_y = ratio - x, acc - y
    product = ratio * acc
    error = (((x * y - product) + x * lo_y) + lo_x * y) + lo_x * lo_y
    total = product + update
    delta = total - product
    residual = (product - (total - delta)) + (update - delta)
    return total + (error + residual)


def attention(q, k, v, mask, scale):
    k = k.repeat_interleave(2, dim=1)
    v = v.repeat_interleave(2, dim=1)
    maximum = None
    acc = None
    total = 0.0
    for start in range(0, q.size(2), 128):
        tile = slice(start, start + 128)
        scores = batch_product(q, k[:, :, tile].transpose(-1, -2)) * scale
        bias = mask[..., tile]
        if bias.dtype == torch.bool:
            scores = scores.masked_fill(~bias, -torch.inf)
        else:
            scores = scores + bias.float()
        logits = scores * 1.4426950408889634
        peak = logits.amax(-1, keepdim=True)
        ratio = 1.0
        if maximum is not None:
            peak = torch.maximum(peak, maximum)
            ratio = exp32(maximum - peak)
        shifted = logits - peak
        weights = exp32(shifted)
        total = fold(total * ratio, weights)
        update = batch_product(exp_bf(shifted, weights), v[:, :, tile])
        acc = update if start == 0 else online_add(acc, ratio, update)
        maximum = peak
    return (acc * (1 / total)).bfloat16().transpose(1, 2).contiguous()
