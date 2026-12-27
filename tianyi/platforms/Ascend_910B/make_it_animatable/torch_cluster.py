"""Single-mesh farthest point sampling for the two PCAE point groups."""

from itertools import count

import numpy as np
import torch

from tianyi.platforms.Ascend_910B.noise import philox_pair

_blocks = count()


def fps(pos, batch, ratio):
    points = pos.detach().cpu().numpy()
    size = len(points)
    if batch.shape != (size,) or size % 256 or batch.any():
        raise ValueError("Expected a single point group with a multiple of 256 points")

    word, _ = philox_pair(torch.initial_seed(), 1, next(_blocks))
    start = word[0] * np.float32(2**-32) + np.float32(2**-33)
    current = int(start * size) % size
    selected = np.empty(int(np.ceil(ratio * size)), dtype=np.int64)
    best = np.full(size, 5e4, dtype=np.float32)
    for index in range(len(selected)):
        selected[index] = current
        if index + 1 == len(selected):
            break
        # Round once per multiply-add, as in the CUDA distance update.
        delta = (points[current] - points).astype(np.float64)
        squared = delta * delta
        distance = squared[:, 0].astype(np.float32)
        for axis in (1, 2):
            distance = (distance + squared[:, axis]).astype(np.float32)
        np.minimum(best, distance, out=best)
        # Equal maxima are resolved by lane first, then by stride.
        lane, step = divmod(int(best.reshape(-1, 256).T.argmax()), size // 256)
        current = step * 256 + lane
    return torch.from_numpy(selected).to(pos.device)
