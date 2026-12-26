"""StepVideo's first self- and cross-attention reductions on the host."""

import math

import torch
from torch.nn.functional import pad

from tianyi.platforms.MUXI_C500._matmul import matmul
from tianyi.platforms.MUXI_C500.wan22_i2v_moe_distill_lightx2v.attention import exp2


def tile(q, k, v, cross):
    n = k.size(1)
    scale = 1 / math.sqrt(q.size(-1)) / math.log(2)
    scores = matmul(q, pad(k, (0, 0, 0, -n % 16)).transpose(1, 2))[..., :n]
    scores = pad(scores, (0, -n % 64), value=-torch.inf).unflatten(-1, (-1, 64))
    peak = scores.amax(-1).flip(-1).cummax(-1).values.flip(-1)
    shift = -peak.unsqueeze(-1) * scale
    if cross:
        p = torch.exp2(torch.addcmul(shift, scores, scores.new_tensor(scale)))
    else:
        p = exp2(scores * scale + shift)
    rescale = torch.exp2 if cross else exp2
    factors = pad(rescale((peak[..., 1:] - peak[..., :-1]) * scale), (0, 1))
    values = pad(v, (0, 0, 0, -n % 64)).split(64, 1)
    output = torch.zeros_like(q, dtype=torch.float32)
    total = torch.zeros_like(output[..., : 1 if cross else 4])
    for j in reversed(range(len(values))):
        weights = p[..., j, :]
        factor = factors[..., j, None]
        output = matmul(weights.bfloat16(), values[j], accumulator=output * factor)
        if cross:
            total = total * factor + weights.sum(-1, keepdim=True)
        else:
            lanes = weights.unflatten(-1, (8, 4, 2)).transpose(-2, -1).flatten(-3, -2)
            total = torch.addcmul(lanes[..., 0, :], total, factor)
            for lane in lanes.unbind(-2)[1:]:
                total = total + lane
    if cross:
        return (output / total).bfloat16()
    a, b, c, d = total.unbind(-1)
    return (output * ((a + c) + (b + d)).reciprocal().unsqueeze(-1)).bfloat16()


def attention(q, k, v, attn_mask=None, **kwargs):
    cross = attn_mask is not None
    lengths = attn_mask[:, 0].sum(-1).tolist() if cross else [k.size(1)] * len(q)
    y = torch.empty_like(q)
    for i, length in enumerate(lengths):
        if i and not cross and all(torch.equal(t[0], t[i]) for t in (q, k, v)):
            y[i].copy_(y[0])
            continue
        for h in range(0, q.size(2), 4):
            a, b, c = (
                t[:, h : h + 4].transpose(0, 1).cpu().contiguous()
                for t in (q[i], k[i, :length], v[i, :length])
            )
            for rows, dest in zip(
                a.split(256, 1), y[i, :, h : h + 4].split(256), strict=True
            ):
                dest.copy_(tile(rows, b, c, cross).transpose(0, 1))
    return y
