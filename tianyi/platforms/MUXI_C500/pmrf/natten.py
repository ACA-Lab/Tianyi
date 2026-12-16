"""PMRF's unfused 2D neighborhood attention for MetaX C500."""

from functools import lru_cache
from types import SimpleNamespace

import torch


def has_fused_na():
    return False


@lru_cache
def window_indices(height, width, size, device):
    # At the edges NATTEN shifts the entire window inside the image.
    rows = (torch.arange(height, device=device) - size // 2).clamp(0, height - size)
    cols = (torch.arange(width, device=device) - size // 2).clamp(0, width - size)
    start = (rows[:, None] * width + cols).flatten()
    return torch.stack(
        [start + dy * width + dx for dy in range(size) for dx in range(size)]
    )


def na2d_qk(q, k, kernel_size):
    batch, heads, height, width, _ = q.shape
    indices = window_indices(height, width, kernel_size, q.device)
    queries = q.flatten(2, 3)
    keys = k.flatten(2, 3)
    scores = [(queries * keys.index_select(2, index)).sum(-1) for index in indices]
    return torch.stack(scores, dim=-1).reshape(batch, heads, height, width, -1)


def na2d_av(attention, v, kernel_size):
    height, width = v.shape[2:4]
    indices = window_indices(height, width, kernel_size, v.device)
    weights = attention.flatten(2, 3)
    values = v.flatten(2, 3)
    output = torch.zeros_like(values)
    for offset, index in enumerate(indices):
        output.add_(weights[..., offset, None] * values.index_select(2, index))
    return output.reshape_as(v)


functional = SimpleNamespace(na2d_qk=na2d_qk, na2d_av=na2d_av)
