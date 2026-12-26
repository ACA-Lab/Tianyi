"""Use online softmax for joint image and text attention."""

import math

import torch
from torch.nn import functional as F

from .ops import accumulate
from .text import denominator, exp


def masked(q, k, v, mask):
    s = math.log2(math.e)
    mask = mask.flatten()
    top = den = y = None
    for i in range(0, k.size(1), 128):
        if not mask[i : i + 128].any():
            continue
        d = accumulate(q, k[:, i : i + 128].transpose(1, 2)).masked_fill(
            ~mask[i : i + 128], -torch.inf
        )
        d = d * (72**-0.5)
        m = d.amax(-1, True)
        if y is not None:
            m = torch.maximum(top, m)
            r = exp(top * s - m * s)
        p = exp(d * s - m * s)
        den = denominator(p, den * r if y is not None else None)
        y = accumulate(
            p.bfloat16(),
            F.pad(v[:, i : i + 128], (0, 8)),
            (y * r).contiguous() if y is not None else None,
        )
        top = m
    return (y[:, :, :72] * den.reciprocal()).bfloat16()


def joint(q, k, v, mask, width=128):
    s = q.float() @ k.float().transpose(-2, -1)
    s.mul_(1 / math.sqrt(q.size(-1)))
    s.masked_fill_(~mask, -torch.inf)
    t = s.unflatten(-1, (-1, width))
    top = t.amax(-1)
    step = 1
    while step < top.size(-1):
        top = torch.cat(
            [top[..., :step], torch.maximum(top[..., step:], top[..., :-step])], -1
        )
        step *= 2
    top.masked_fill_(top == -torch.inf, torch.finfo(torch.float32).min)
    gain = (top - top[..., -1:]).exp_()
    p = t.sub_(top.unsqueeze(-1)).exp_()
    denom = (p.sum(-1) * gain).sum(-1, keepdim=True)
    weights = p.bfloat16().float().mul_(gain.unsqueeze(-1)).flatten(-2)
    return ((weights @ v.float()) / denom).bfloat16()
