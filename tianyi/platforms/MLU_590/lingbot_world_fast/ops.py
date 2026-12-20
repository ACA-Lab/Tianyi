"""Numerical operations for LingBot World's four-way sequence parallel path."""

import math

import torch
from torch.nn import functional as F

from tianyi.platforms.MLU_590.a100_noise import normal_noise


class Noise:
    """Carry the Philox offset from the initial latent through all seven chunks."""

    def __init__(self, seed):
        self.seed = seed
        self.offset = 0

    def __call__(self, *shape, device, dtype):
        if len(shape) == 1:
            shape = shape[0]
        values, self.offset = normal_noise(self.seed, math.prod(shape), self.offset)
        return torch.from_numpy((values + 0.0).reshape(shape)).to(
            device=device, dtype=dtype
        )


def linear(layer, x):
    return F.linear(x, layer.weight.float(), layer.bias.float())


def sequence(layers, x):
    for layer in layers:
        x = linear(layer, x) if isinstance(layer, torch.nn.Linear) else layer(x)
    return x


@torch.amp.autocast("mlu", enabled=False)
def patch_embedding(layer, x):
    patches = F.conv3d(x.bfloat16(), layer.weight.bfloat16(), stride=layer.stride)
    return patches + layer.bias.bfloat16().view(1, -1, 1, 1, 1)


def attend(query, key, value, padding):
    scores = query @ key.transpose(-1, -2)
    scores.mul_(1 / math.sqrt(query.size(-1)))
    scores[..., :padding] = -torch.inf
    blocks = scores.unflatten(-1, (-1, 64))
    # Keep the running maximum in the same block order as FlashAttention 2.
    peak = blocks.amax(-1)
    step = 1
    while step < peak.size(-1):
        updated = torch.maximum(peak[..., step:], peak[..., :-step])
        peak = torch.cat((peak[..., :step], updated), -1)
        step *= 2
    scale = (peak - peak[..., -1:]).exp_()
    weights = blocks.sub_(peak.unsqueeze(-1)).exp_()
    total = (weights.sum(-1) * scale).sum(-1, keepdim=True)
    rounded = weights.bfloat16().float().mul_(scale.unsqueeze(-1))
    return ((rounded.flatten(-2) @ value) / total).bfloat16()


@torch.amp.autocast("mlu", enabled=False)
def attention(q, k, v, k_lens=None):
    if k_lens is not None:
        raise ValueError("LingBot Fast expects unmasked text embeddings")
    query, key, value = [x.transpose(1, 2).bfloat16().float() for x in (q, k, v)]
    padding = -key.size(-2) % 64
    if padding:
        key = F.pad(key, (0, 0, 0, padding))
        value = F.pad(value, (0, 0, 0, padding))
    key, value = key.flip(-2), value.flip(-2)
    chunks = [attend(x, key, value, padding) for x in query.split(256, dim=2)]
    return torch.cat(chunks, dim=2).transpose(1, 2).contiguous().to(q.dtype)
