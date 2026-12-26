"""PMRF neighborhood attention with full windows at the image boundaries."""

from functools import lru_cache

import torch


@lru_cache(maxsize=8)
def window_indices(height, width, size, device):
    # Shift the whole window inward when its center is close to an edge.
    radius = size // 2
    rows = (torch.arange(height, device=device) - radius).clamp(0, height - size)
    cols = (torch.arange(width, device=device) - radius).clamp(0, width - size)
    start = (rows[:, None] * width + cols).flatten()
    return [start + y * width + x for y in range(size) for x in range(size)]


def neighborhood_attention(query, key, value, size):
    batch, heads, height, width, dim = query.shape
    indices = window_indices(height, width, size, query.device)
    q, k, v = (
        t.reshape(batch, heads, height * width, dim) for t in (query, key, value)
    )
    scores = [(q * k.index_select(2, index)).sum(dim=-1) for index in indices]
    weights = torch.stack(scores, dim=-1).softmax(dim=-1).to(v.dtype)
    result = torch.zeros_like(v)
    for offset, index in enumerate(indices):
        result.add_(weights[..., offset, None] * v.index_select(2, index))
    return result.reshape_as(value)
