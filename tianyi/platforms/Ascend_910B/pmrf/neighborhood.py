"""PMRF's 7 × 7 neighborhood attention with shifted windows at image edges."""

from functools import lru_cache

import torch


@lru_cache(maxsize=8)
def window_map(height, width, device):
    # Each 4 × 4 query tile needs at most 10 × 10 keys. Pad to a multiple of 16.
    y, x = torch.meshgrid(
        torch.arange(0, height, 4), torch.arange(0, width, 4), indexing="ij"
    )
    y, x = y.reshape(-1, 1), x.reshape(-1, 1)
    i = torch.arange(16)
    top = (y + i // 4 - 3).clamp(0, height - 7)
    left = (x + i % 4 - 3).clamp(0, width - 7)

    j = torch.arange(112)
    ky = (y - 3).clamp(0, height - 10) + j.clamp_max(99) // 10
    kx = (x - 3).clamp(0, width - 10) + j.clamp_max(99) % 10
    dy = ky[:, None, :] - top[:, :, None]
    dx = kx[:, None, :] - left[:, :, None]
    inside = (dy >= 0) & (dy < 7) & (dx >= 0) & (dx < 7) & (j < 100)
    mask = torch.zeros_like(inside, dtype=torch.float32).masked_fill_(
        ~inside, -torch.inf
    )
    return (ky * width + kx).flatten().to(device), mask.to(device)


def neighborhood(q, k, v, kernel_size):
    batch, heads, height, width, dim = q.shape
    if kernel_size != 7 or min(height, width) < 10 or height % 4 or width % 4:
        raise ValueError("PMRF requires 7 × 7 windows and complete 4 × 4 query tiles")
    index, mask = window_map(height, width, q.device)
    tiles = height * width // 16

    def gather(tensor):
        flat = tensor.reshape(batch * heads, height * width, dim).contiguous()
        return torch.index_select(flat, 1, index).reshape(-1, 112, dim)

    queries = q.reshape(batch * heads, height // 4, 4, width // 4, 4, dim)
    queries = queries.transpose(2, 3).reshape(-1, 16, dim)
    scores = torch.bmm(queries, gather(k).transpose(-2, -1))
    scores = scores.reshape(batch * heads, tiles, 16, 112) + mask
    weights = torch.softmax(scores, dim=-1).reshape(-1, 16, 112)
    output = torch.bmm(weights, gather(v))
    output = output.reshape(batch, heads, height // 4, width // 4, 4, 4, dim)
    return output.transpose(3, 4).reshape_as(q)
