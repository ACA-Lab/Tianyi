"""Farthest point sampling for Make-It-Animatable's two half-mesh passes."""

import math

import torch


def fps(pos, batch, ratio, random_start=True):
    count = len(pos)
    if (
        pos.shape != (16384, 3)
        or pos.dtype != torch.float32
        or torch.count_nonzero(batch)
    ):
        raise ValueError("Expected a single half-mesh with 16,384 FP32 points.")

    # CUDA resolves ties by thread index first, then by point within the thread.
    order = torch.arange(count, device=pos.device).reshape(-1, 256).T.flatten()
    points = pos.index_select(0, order)
    if random_start:
        start = (torch.rand(1, dtype=pos.dtype, device=pos.device) * count).long()
    else:
        start = torch.zeros(1, dtype=torch.long, device=pos.device)

    selected = [start]
    anchor = pos.index_select(0, start)
    closest = pos.new_full((count,), 5e4)
    for _ in range(math.ceil(ratio * count) - 1):
        diff = points - anchor
        closest = torch.minimum(closest, (diff * diff).sum(dim=-1))
        index = closest.argmax().reshape(1)
        selected.append(order.index_select(0, index))
        anchor = points.index_select(0, index)
    return torch.cat(selected)
