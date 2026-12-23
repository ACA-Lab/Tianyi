"""Squared Chamfer loss for ActionBench's gradient-based alignment."""

import torch


@torch.no_grad()
def nearest(source, target):
    matches = []
    for query in source.split(1024):
        best = torch.full_like(query[:, 0], float("inf"))
        index = torch.zeros_like(best, dtype=torch.long)
        for start in range(0, len(target), 1024):
            block = target[start : start + 1024]
            delta = query[:, None] - block
            distance, local = delta.square().sum(dim=-1).min(dim=1)
            closer = distance < best
            best = torch.where(closer, distance, best)
            index = torch.where(closer, local + start, index)
        matches.append(index)
    return torch.cat(matches)


def directed(source, target):
    # Keep the residual differentiable while holding the nearest indices fixed.
    delta = source - target[nearest(source, target)]
    return delta.square().sum(dim=-1).mean()


def alignment_loss(source, target):
    forward = torch.stack([directed(x, y) for x, y in zip(source, target, strict=True)])
    backward = torch.stack(
        [directed(y, x) for x, y in zip(source, target, strict=True)]
    )
    return forward + backward
