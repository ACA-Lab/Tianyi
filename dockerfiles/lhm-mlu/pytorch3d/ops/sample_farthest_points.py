"""Deterministic CPU farthest-point sampling matching PyTorch3D 0.7.9 behavior."""

from __future__ import annotations

import torch


def sample_farthest_points(points, lengths=None, K=500, random_start_point=False):
    if points.ndim != 3 or points.shape[-1] < 1:
        raise ValueError("points must be [N,P,D] with D >= 1")
    batch_size, point_count, _ = points.shape
    device = points.device
    source = points.detach().cpu()
    if source.dtype != torch.float32:
        source = source.to(torch.float32)

    if lengths is None:
        length_work = torch.full((batch_size,), point_count, dtype=torch.int64)
    else:
        length_work = lengths.detach().cpu().to(torch.int64)
        if length_work.shape != (batch_size,):
            raise ValueError("points and lengths must have same batch dimension")
        if int(length_work.max()) > point_count:
            raise ValueError("a value in lengths was too large")

    if isinstance(K, int):
        k_work = torch.full((batch_size,), K, dtype=torch.int64)
        max_k = K
    else:
        k_work = torch.as_tensor(K, dtype=torch.int64).detach().cpu().reshape(-1)
        if k_work.shape[0] != batch_size:
            raise ValueError("K and points must have the same batch dimension")
        max_k = int(k_work.max())

    sampled = torch.zeros((batch_size, max_k, points.shape[-1]), dtype=torch.float32)
    indices = torch.full((batch_size, max_k), -1, dtype=torch.int64)
    for batch in range(batch_size):
        count = int(length_work[batch])
        k_count = min(int(k_work[batch]), count)
        if k_count <= 0:
            continue
        cloud = source[batch, :count]
        start = (
            int(torch.randint(high=count, size=(1,)).item())
            if random_start_point
            else 0
        )
        chosen = [start]
        minimum = torch.sum((cloud - cloud[start]) ** 2, dim=-1)
        for _ in range(1, k_count):
            index = int(torch.argmax(minimum).item())
            chosen.append(index)
            distance = torch.sum((cloud - cloud[index]) ** 2, dim=-1)
            minimum = torch.minimum(minimum, distance)
        chosen_tensor = torch.tensor(chosen, dtype=torch.int64)
        indices[batch, :k_count] = chosen_tensor
        sampled[batch, :k_count] = cloud.index_select(0, chosen_tensor)

    return sampled.to(device=device), indices.to(device=device)
