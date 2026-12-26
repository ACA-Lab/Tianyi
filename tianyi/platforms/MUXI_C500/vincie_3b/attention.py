"""Reproduce VINCIE's BF16 projections and joint image-text attention."""

import math

import numpy as np
import torch
from torch.nn.functional import pad

from tianyi.platforms.MUXI_C500._matmul import matmul
from tianyi.platforms.MUXI_C500.ctm_lsun_bedroom.rounding import adjust, rsqrt


def project(layer, *, left_pad=0, text=False):
    native = layer.forward
    weight = pad(
        layer.weight.detach().cpu().bfloat16().float(), (left_pad, 0)
    ).T.contiguous()
    bias = (
        layer.bias.detach().cpu().bfloat16().float() if layer.bias is not None else None
    )

    def forward(x):
        # The reference trace uses grouped accumulation at these two lengths.
        if text and len(x) not in (44, 141):
            return native(x)
        values = pad(x.detach().cpu().bfloat16(), (left_pad, 0))
        if text and len(x) == 44 and weight.size(0) == 5120:
            # Alternate 32-channel stripes between two independent accumulators.
            columns = torch.arange(5120).view(-1, 2, 32).transpose(0, 1).flatten()
            stripes = values[:, columns].reshape(len(x), 2, -1).transpose(0, 1)
            left, right = matmul(
                stripes, weight[columns].reshape(2, -1, weight.size(1))
            ).unbind()
            result = left + right
        else:
            result = matmul(values, weight)
        if bias is not None:
            result += bias
        return result.bfloat16().to(x.device)

    layer.forward = forward


def video_norm(layer, x):
    values = x.cpu()
    total = sum(values.float().square().reshape(len(x), 20, 4, 32).unbind(-2))
    while total.size(-1) > 1:
        total = total[..., ::2] + total[..., 1::2]
    inverse = rsqrt((total / 128 + layer.eps).numpy())
    normalized = (values * torch.from_numpy(inverse)).bfloat16()
    return (normalized * layer.weight.detach().cpu()).to(x.device)


def rotary(layer, inputs, outputs):
    q, k, shape, _, _, text_shape, cache = inputs
    frequencies, _ = cache("mmrope_freqs_3d", layer.get_freqs, shape, text_shape)
    angles = frequencies.detach().cpu().float().numpy()
    cos, sin = (
        torch.from_numpy(
            adjust(fn(angles.astype(np.float64)).astype(np.float32), angles, name, -4)
        )
        for fn, name in ((np.cos, "cos"), (np.sin, "sin"))
    )

    def rotate(x):
        # The last two channels of each video head bypass 3D rotary embedding.
        head = x.cpu().float()
        pairs = head[..., :126]
        a, b = pairs.unflatten(-1, (-1, 2)).unbind(-1)
        other = torch.stack((-b, a), -1).flatten(-2)
        rotated = pairs * cos[:, None] + other * sin[:, None]
        return torch.cat((rotated, head[..., 126:]), -1).to(x)

    return rotate(q), rotate(k), outputs[2], outputs[3]


def single_attention(q, k, v, **kwargs):
    # Each worker processes a single unpadded sequence.
    with torch.autocast("cuda", enabled=False):
        query, key, value = (x.transpose(0, 1).unsqueeze(0).float() for x in (q, k, v))
        logits = (query @ key.transpose(-1, -2)) * (q.size(-1) ** -0.5)
        result = logits.softmax(-1) @ value
    return result.squeeze(0).transpose(0, 1).contiguous().to(q.dtype)


def joint_attention(q, k, v, **kwargs):
    query, key, value = (x.cpu().transpose(0, 1).float() for x in (q, k, v))
    scale = math.log2(math.e) / math.sqrt(query.size(-1))
    result = torch.zeros_like(query)
    maximum = torch.full_like(query[..., :1], -torch.inf)
    denominator = torch.zeros_like(maximum)
    for keys, values in zip(key.split(128, 1), value.split(128, 1), strict=True):
        padding = -keys.size(1) % 16
        scores = matmul(query, pad(keys, (0, 0, 0, padding)).transpose(1, 2))[
            ..., : keys.size(1)
        ]
        peak = torch.maximum(maximum, scores.amax(-1, keepdim=True))
        correction = ((maximum - peak) * scale).exp2()
        weights = ((scores - peak) * scale).exp2()
        denominator = denominator * correction + weights.sum(-1, keepdim=True)
        result = result * correction + matmul(
            pad(weights.bfloat16(), (0, padding)), pad(values, (0, 0, 0, padding))
        )
        maximum = peak
    return (result / denominator).transpose(0, 1).contiguous().to(q)
