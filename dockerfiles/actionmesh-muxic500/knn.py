"""Use CPU nearest-neighbor indices and keep the ICP residuals in PyTorch."""

from concurrent.futures import ThreadPoolExecutor
from types import SimpleNamespace

import numpy as np
import torch
from scipy.spatial import cKDTree

workers = ThreadPoolExecutor(max_workers=20)


def knn_gather(y, idx, lengths):
    batch = torch.arange(len(y), device=y.device)
    return y[batch[:, None, None], idx]


def nearest(pair):
    query, target = pair
    tree = target if isinstance(target, cKDTree) else cKDTree(target)
    return tree.query(query, k=1)[1]


def knn_points(x, y, lengths1, lengths2, norm, K):
    if K != 1 or norm != 2:
        raise ValueError("ActionBench ICP requires one Euclidean nearest neighbor")
    query = x.detach().numpy()
    target = y.detach().numpy()
    # ICP expands a single scan across the initial rotations.
    if target.strides[0] == 0:
        target = [cKDTree(target[0])] * len(query)
    indices = np.stack(list(workers.map(nearest, zip(query, target))))
    idx = torch.from_numpy(indices).unsqueeze(-1)
    residual = x - knn_gather(y, idx, lengths2).squeeze(2)
    return SimpleNamespace(idx=idx, dists=residual.square().sum(-1, keepdim=True))
