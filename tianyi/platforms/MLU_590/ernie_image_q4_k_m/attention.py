"""Ministral BF16 attention with separate prefill and decode reduction orders."""

import math

import torch
from torch.nn import functional as F

from . import arithmetic, projection


def norm(x, weight, eps):
    squares = x.float().square()
    if x.numel() == 3072:
        groups = F.pad(squares.reshape(1, 768, 4), (0, 0, 0, 256)).reshape(1, 2, 512, 4)
        total = sum(sum(groups.unbind(1)).unbind(-1))
        while total.size(1) > 32:
            total = sum(total.chunk(2, 1))
    else:
        groups = squares.reshape(-1, 24, 32, 4)
        total = sum(sum(groups.unbind(1)).unbind(2))
    while total.size(1) > 1:
        total = total[:, ::2] + total[:, 1::2]
    variance = total.cpu().reshape(*x.shape[:-1], 1) * (1 / 3072)
    scale = arithmetic.rsqrt(variance + torch.tensor(eps, dtype=torch.bfloat16).float())
    return (x.float() * scale.to(x.device)).bfloat16() * weight


def grouped_product(x, weight, matmul, initial=None):
    # Four query heads share each key and value head.
    heads = []
    for h in range(32):
        args = (x[0, h], weight[0, h // 4])
        heads.append(matmul(*args) if initial is None else matmul(*args, initial[0, h]))
    return torch.stack(heads).unsqueeze(0)


def partial_sums(weights):
    groups = weights.reshape(*weights.shape[:-1], -1, 4, 2)
    return sum(groups.transpose(-2, -3).flatten(-2).unbind(-1))


def prefill(q, k, v, mask):
    scores = grouped_product(q, k, projection.matmul).cpu()
    mask = mask.float().cpu()
    peak = torch.full_like(scores[..., :1], -torch.inf)
    denom = torch.zeros_like(peak)
    output = torch.zeros_like(q, dtype=torch.float32)
    log2e = torch.tensor(math.log2(math.e))
    for start in range(0, q.size(2), 64):
        block = slice(start, start + 64)
        logits = scores[..., block] * (128**-0.5) + mask[..., block]
        new_peak = torch.maximum(peak, logits.amax(-1, keepdim=True))
        weights = arithmetic.exp2(torch.addcmul(-new_peak * log2e, logits, log2e))
        scale = arithmetic.exp2(torch.addcmul(-new_peak * log2e, peak, log2e))
        pad = (0, 64 - weights.size(-1))
        weights = F.pad(weights, pad)
        values = F.pad(v[:, :, block, :].transpose(-1, -2).contiguous(), pad)
        output = grouped_product(
            weights.bfloat16().to(q.device),
            values,
            projection.matmul,
            output * scale.to(q.device),
        )
        partial = partial_sums(weights)
        denom = torch.addcmul(partial, denom, scale)
        peak = new_peak
    a, b, c, d = denom.split(1, -1)
    return (output * arithmetic.reciprocal((a + b) + (c + d)).to(q.device)).bfloat16()


def combine(outputs, log_sums):
    logs = torch.stack(log_sums)
    peak = logs.amax(0)
    terms = arithmetic.exp(logs - peak)
    # Pad to a power of two before summing equal halves.
    pad = (1 << (len(terms) - 1).bit_length()) - len(terms)
    if pad:
        terms = torch.cat([terms, terms.new_zeros((pad, *terms.shape[1:]))])
    while len(terms) > 1:
        terms = sum(terms.chunk(2))
    shift = peak + arithmetic.log(terms[0])
    weights = arithmetic.exp(logs - shift)
    result = outputs[0] * weights[0]
    for i in range(1, len(outputs)):
        result = torch.addcmul(result, outputs[i], weights[i])
    return result.bfloat16()


def decode(q, k, v):
    scores = grouped_product(q, k, projection.vector).cpu()
    scale = torch.tensor(128**-0.5)
    factor = torch.tensor(128**-0.5 * math.log2(math.e))
    outputs = []
    log_sums = []
    for start in range(0, k.size(2), 128):
        block = slice(start, start + 128)
        logits = scores[..., block]
        peak = logits.amax(-1, keepdim=True)
        weights = arithmetic.exp2(logits * factor - peak * factor)
        pad = (0, 128 - weights.size(-1))
        weights = F.pad(weights, pad)
        a, b, c, d = partial_sums(weights).split(1, -1)
        denom = (a + c) + (b + d)
        values = F.pad(v[:, :, block, :].transpose(-1, -2).contiguous(), pad)
        out = grouped_product(
            weights.bfloat16().to(q.device), values, projection.vector
        )
        outputs.append(out.cpu() * torch.reciprocal(denom))
        log_sums.append(torch.addcmul(arithmetic.log(denom, fast=True), peak, scale))
    return combine(outputs, log_sums).to(q.device)
