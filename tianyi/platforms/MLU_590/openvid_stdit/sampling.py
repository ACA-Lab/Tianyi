"""MLU attention and A100 noise for the OpenVid IDDPM sampler."""

from math import prod

import torch
import torch.nn.functional as F

from tianyi.platforms.MLU_590.a100_noise import normal_noise


class Noise:
    def __init__(self, seed):
        self.seed = seed
        self.offset = 0

    def __call__(self, shape, device):
        values, self.offset = normal_noise(self.seed, prod(shape), self.offset)
        return torch.from_numpy(values).view(shape).to(device)


def attention(q, k, v, dropout):
    result = F.scaled_dot_product_attention(
        q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2), dropout_p=dropout
    )
    return result.transpose(1, 2).contiguous()


def cross_attention(q, k, v, query_length, lengths, dropout):
    if lengths is None:
        return attention(q, k, v, dropout)
    # The prompt and the unconditional branch share a packed text tensor.
    blocks = zip(
        q.split(query_length, dim=1),
        k.split(lengths, dim=1),
        v.split(lengths, dim=1),
        strict=True,
    )
    return torch.cat([attention(qi, ki, vi, dropout) for qi, ki, vi in blocks], dim=1)
