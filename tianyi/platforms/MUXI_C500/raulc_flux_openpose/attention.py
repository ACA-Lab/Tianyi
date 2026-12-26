"""Use the A100 tile order in the first two XFlux double-stream blocks."""

import math
from functools import partial
from unittest.mock import patch

import numpy as np
import torch
from src.flux.math import apply_rope
from src.flux.modules import layers

from tianyi.platforms.MUXI_C500._matmul import matmul
from tianyi.platforms.MUXI_C500.ctm_lsun_bedroom.rounding import adjust

SCALE = math.log2(math.e) / math.sqrt(128)


def exp2(x):
    values = x.contiguous().numpy()
    result = np.exp2(values.astype(np.float64)).astype(np.float32)
    adjust(result, values, "ex2", -26, (values <= -(2**-26)) & (values >= -125))
    return torch.from_numpy(result)


def attention_heads(q, k, v):
    high = torch.full_like(q[..., :1], -torch.inf)
    output = torch.zeros_like(q)
    denominator = 0
    for keys, values in reversed(list(zip(k.split(64, dim=2), v.split(64, dim=2)))):
        scores = matmul(q, keys.transpose(-1, -2))
        peak = torch.maximum(high, scores.amax(-1, keepdim=True))
        factor = exp2((high - peak) * SCALE)
        weights = exp2(torch.addcmul(-peak * SCALE, scores, torch.tensor(SCALE)))
        output = matmul(weights.bfloat16(), values, accumulator=output * factor)

        # Four lanes each sum two adjacent weights per group of eight.
        lanes = weights.unflatten(-1, (8, 4, 2)).transpose(-3, -2).flatten(-2)
        denominator = denominator * factor
        for term in lanes.unbind(-1):
            denominator = denominator + term
        high = peak

    a, b, c, d = denominator.unbind(-1)
    scale = ((a + c) + (b + d)).reciprocal()
    return (output * scale.unsqueeze(-1)).bfloat16()


def attention(q, k, v, pe):
    q, k = apply_rope(q, k, pe)
    output = attention_heads(q.cpu(), k.cpu(), v.cpu())
    return output.to(q).transpose(1, 2).flatten(2)


def attend(forward, *args, **kwargs):
    with patch.object(layers, "attention", attention):
        return forward(*args, **kwargs)


def install(model):
    for block in model.double_blocks[:2]:
        block.forward = partial(attend, block.forward)
