"""Cosmos-H query and key normalization and rotary embeddings for C500."""

import torch
from torch import nn


class QKNorm(nn.Module):
    def __init__(self, dim, eps=1e-6):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(dim))
        self.eps = eps

    def reset_parameters(self):
        nn.init.ones_(self.weight)

    def forward(self, x):
        # Transformer Engine rounds to BF16 after multiplying by the scale.
        values = x.float()
        norm = torch.rsqrt(values.square().mean(-1, keepdim=True) + self.eps)
        return (values * norm * self.weight.float()).to(x.dtype)


def apply_rotary_pos_emb(x, freqs):
    angle = freqs.transpose(0, 1).float()
    values = x.float()
    left, right = values.chunk(2, dim=-1)
    rotated = torch.cat((-right, left), dim=-1)
    return (values * angle.cos() + rotated * angle.sin()).to(x.dtype)
