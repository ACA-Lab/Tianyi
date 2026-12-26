"""Reproduce the tile order used by the FP16 Text2Video-Zero sampler."""

import math
from unittest.mock import patch

import torch
from torch.nn import functional as F

from tianyi.platforms.MLU_590.ernie_image_q4_k_m.arithmetic import exp2, log
from tianyi.platforms.MLU_590.ernie_image_q4_k_m.tables import load
from tianyi.platforms.MLU_590.wan13b_causvid_musubi.ops import fuse, project


def merge_exp(x):
    # Keep both halves of log2(e) when reducing the exponent.
    hi, lo = torch.tensor([0x3FB8AA3B, 0x32A57060], dtype=torch.int32).view(
        torch.float32
    )
    power = (fuse(x, hi / 252, 0.5).clamp(0, 1).double() * 252 - 126).floor().float()
    residual = fuse(x, lo, fuse(x, hi, -power))
    index = (residual * (1 << 24)).floor().long()
    positive = torch.ldexp(
        load("positive")[index & 0xFFFFFF], power.int() + (index >> 24).int()
    )
    negative = torch.ldexp(exp2(residual.clamp_max(0)), power.int())
    return torch.where(residual > 0, positive, negative)


def merge(left, right):
    a, b = left[0], right[0]
    peaks = torch.stack([left[1], right[1]])
    maximum = peaks.amax(0)
    sums = merge_exp(peaks - maximum).sum(0)
    index = sums.contiguous().view(torch.int32).long() - (127 << 23)
    values = load("ln0")
    logarithm = torch.where(
        index == len(values), math.log(2), values[index.clamp_max(len(values) - 1)]
    )
    weights = merge_exp(peaks - (maximum + logarithm))
    return fuse(b, weights[1], a * weights[0]).half()


def reduce_tiles(scores, value, width, *, split=False):
    rows, dim = len(scores), value.size(1)
    scale = torch.tensor(1 / math.sqrt(dim))
    factor = (
        scale * math.log2(math.e)
        if dim == 80
        else torch.tensor(math.log2(math.e) / math.sqrt(dim))
    )
    peak = torch.full((rows, 1), -torch.inf)
    sums = torch.zeros(rows, 4)
    output = torch.zeros(rows, dim)
    for start in reversed(range(0, len(value), width)):
        tile = scores[:, start : start + width]
        previous = peak
        peak = torch.maximum(peak, tile.amax(-1, keepdim=True))
        alpha = exp2((previous - peak) * factor)
        weights = exp2(tile * factor - peak * factor)
        output = project(weights.half(), value[start : start + width], output * alpha)
        parts = weights.view(rows, -1, 4, 2).transpose(1, 2).flatten(-2).unbind(-1)
        sums = torch.addcmul(parts[0], sums, alpha)
        for part in parts[1:]:
            sums = sums + part

    a, b, c, d = sums.unbind(1)
    denominator = ((a + c) + (b + d))[:, None]
    result = output * (1 / denominator)
    if split:
        return result, (peak.double() * scale + log(denominator, fast=True)).float()
    return result.half()


def attention_head(q, k, v, batch):
    cross = len(k) == 77
    if cross:
        k, v = (F.pad(x, (0, 0, 0, 51)) for x in (k, v))
    scores = project(q, k.T)
    if cross:
        scores[:, 77:] = -torch.inf
    dim = q.size(1)
    if dim == 40:
        return reduce_tiles(scores, v, 128)
    if dim == 80 and (cross or batch == 8):
        return reduce_tiles(scores, v, 64)
    if dim == 160 and not cross:
        return reduce_tiles(scores, v, min(32, len(k)))

    # The two-way split stores a separate log normalizer for each half.
    left, right = scores.chunk(2, 1)
    first, last = v.chunk(2, 0)
    return merge(
        reduce_tiles(left, first, len(first), split=True),
        reduce_tiles(right, last, len(last), split=True),
    )


def attention(query, key, value, attn_mask=None, dropout_p=0.0, is_causal=False):
    if attn_mask is not None or dropout_p or is_causal:
        raise ValueError("Expected unmasked cross-frame attention")
    batch, heads, length, dim = query.shape
    if (
        batch not in (2, 8)
        or heads != 8
        or (length, dim) not in {(1024, 40), (256, 80), (64, 160), (16, 160)}
    ):
        raise ValueError(f"Unexpected Text2Video-Zero query shape {query.shape}")
    inputs = [t.cpu().flatten(0, 1) for t in (query, key, value)]
    output = [attention_head(q, k, v, batch) for q, k, v in zip(*inputs, strict=True)]
    return torch.stack(output).view_as(query).to(query.device)


def install():
    from diffusers.pipelines.text_to_video_synthesis import (
        pipeline_text_to_video_zero as pipeline,
    )

    class CrossFrameAttention(pipeline.CrossFrameAttnProcessor2_0):
        def __call__(
            self, attn, hidden_states, encoder_hidden_states=None, attention_mask=None
        ):
            with patch.object(F, "scaled_dot_product_attention", attention):
                return super().__call__(
                    attn, hidden_states, encoder_hidden_states, attention_mask
                )

    pipeline.CrossFrameAttnProcessor2_0 = CrossFrameAttention
