"""PyTorch implementation of farthest-point sampling for equal-size clouds."""

import torch


def sample_farthest_points(points, lengths, K, start_idxs, max_K):
    batch, size, _ = points.shape
    if not (lengths == size).all() or not (K == K[0]).all():
        raise ValueError("ActionMesh expects equal point counts within a batch")
    rows = torch.arange(batch, device=points.device)
    indices = torch.empty((batch, int(K[0])), dtype=torch.long, device=points.device)
    distances = torch.full((batch, size), 1e10, device=points.device)
    current = start_idxs
    for column in range(indices.shape[1]):
        indices[:, column] = current
        delta = points - points[rows, current][:, None]
        distances = torch.minimum(distances, delta.square().sum(-1))
        current = distances.argmax(-1)
    return indices
