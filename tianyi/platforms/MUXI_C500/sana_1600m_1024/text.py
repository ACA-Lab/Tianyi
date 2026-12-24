"""Encode the empty and expanded SANA captions with the BF16 Gemma decoder."""

import math
from functools import partial
from unittest.mock import patch

import torch
from torch.nn import functional as F

from tianyi.platforms.MUXI_C500._matmul import matmul

from .ops import exp2, row_sum, table


def rms_norm(weight, x):
    v = x.float()
    groups = v.square().reshape(*x.shape[:-1], -1, 32, 4)
    lanes = sum(groups.unbind(-3))
    sums = sum(lanes.unbind(-1))
    while sums.size(-1) > 1:
        sums = sums[..., ::2] + sums[..., 1::2]
    var = sums * (1 / x.size(-1)) + 1e-6
    index = (var.view(torch.int32) - (127 << 23)) & 0xFFFFFF
    inv = var.double().rsqrt().float().view(torch.int32) + table("rsqrt")[index.long()]
    return (v * inv.view(torch.float32) * (1 + weight.float())).bfloat16()


def gelu(x):
    return table("gelu").view(torch.bfloat16)[x.view(torch.int16).int() & 65535]


def empty_projection(x, weight):
    # The empty caption uses a shorter sequence and two partial reductions.
    width = 4608 if weight.size(1) == 9216 else weight.size(1)
    parts = []
    for a, w in zip(x.split(width, -1), weight.split(width, 1)):
        if weight.shape == (1024, 2304):
            a = a.reshape(-1, 36, 2, 32).transpose(1, 2).reshape(1, -1, 2304)
            w = w.reshape(-1, 36, 2, 32).transpose(1, 2).reshape(-1, 2304)
            parts.append(
                sum(matmul(t[0], u.T) for t, u in zip(a.chunk(2, -1), w.chunk(2, -1)))
            )
        else:
            parts.append(matmul(a[0], w.T))
    return (parts[0].bfloat16() + sum(parts[1:])).bfloat16()[None]


def projection(encoder, weight, x):
    if encoder.empty:
        return empty_projection(x, weight)
    width = 3072 if weight.size(1) == 9216 else weight.size(1)
    y = None
    for a, w in zip(x.split(width, -1), weight.split(width, 1)):
        a = a.float().contiguous()
        b = w.float().T.contiguous()
        part = a @ b
        part[:, : encoder.active] = matmul(a[:, : encoder.active], b[None])
        y = (part if y is None else y + part).bfloat16()
    return y


def attention(active, q, k, v, attn_mask=None, **options):
    # Gemma uses a causal mask. Only visit tiles containing non-padding keys.
    stop = ((active + 127) // 128) * 128
    scale = q.size(-1) ** -0.5
    scores = matmul(q, k[..., :stop, :].transpose(-2, -1)) * scale * math.log2(math.e)
    mask = attn_mask[..., :stop]
    scores.masked_fill_(~mask if mask.dtype == torch.bool else mask != 0, -torch.inf)
    peak = torch.full_like(scores[..., :1], -torch.inf)
    numerator = torch.zeros_like(q, dtype=torch.float32)
    denominator = torch.zeros_like(peak)
    for start in range(0, stop, 128):
        tile = scores[..., start : start + 128]
        high = torch.maximum(peak, tile.amax(-1, True))
        probs = exp2(tile - high)
        factor = exp2(peak - high)
        denominator = denominator * factor
        for subtotal in row_sum(probs).split(1, -1):
            denominator = denominator + subtotal
        term = matmul(probs.bfloat16(), v[..., start : start + 128, :])
        numerator = torch.addcmul(term, numerator, factor)
        peak = high
    return (numerator * denominator.reciprocal()).bfloat16()


class CaptionEncoder:
    def __init__(self, model):
        self.model = model.cpu()
        for layer in model.modules():
            if isinstance(layer, torch.nn.Linear):
                layer.forward = partial(projection, self, layer.weight)
            elif type(layer).__name__ == "Gemma2RMSNorm":
                layer.forward = partial(rms_norm, layer.weight)
        for block in model.layers:
            block.mlp.act_fn.forward = gelu

    def __call__(self, ids, mask):
        self.active = int(mask.sum())
        self.empty = ids.size(-1) == 300
        with patch.object(
            F, "scaled_dot_product_attention", partial(attention, self.active)
        ):
            hidden = self.model(ids.cpu(), mask.cpu())[0]
        return (hidden.to(ids.device),)
