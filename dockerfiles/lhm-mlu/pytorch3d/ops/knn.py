"""Exact CPU KNN used for SMPL-X dense-point-to-template queries."""

from __future__ import annotations

from collections import namedtuple

import torch
from scipy.spatial import cKDTree

KNN = namedtuple("KNN", "dists idx knn")


def knn_points(
    p1, p2, lengths1=None, lengths2=None, K=1, return_nn=False, return_sorted=True
):
    if (
        p1.ndim != 3
        or p2.ndim != 3
        or p1.shape[0] != p2.shape[0]
        or p1.shape[-1] != 3
        or p2.shape[-1] != 3
    ):
        raise ValueError("knn_points expects p1 and p2 as [N,P,3]")
    if isinstance(K, (list, tuple)):
        K = K[0]
    K = int(K)
    device, dtype = p1.device, p1.dtype
    distances_out, indices_out, nearest_out = [], [], []
    for batch in range(p1.shape[0]):
        source = (
            p1[batch, : int(lengths1[batch]) if lengths1 is not None else p1.shape[1]]
            .detach()
            .cpu()
            .double()
            .numpy()
        )
        target = (
            p2[batch, : int(lengths2[batch]) if lengths2 is not None else p2.shape[1]]
            .detach()
            .cpu()
            .double()
            .numpy()
        )
        k_eff = min(K, len(target))
        euclidean, idx = cKDTree(target).query(source, k=k_eff)
        if k_eff == 1:
            euclidean = euclidean[:, None]
            idx = idx[:, None]
        if not return_sorted:
            pass
        distances_out.append(torch.as_tensor(euclidean**2, dtype=dtype, device=device))
        idx_tensor = torch.as_tensor(idx, dtype=torch.long, device=device)
        indices_out.append(idx_tensor)
        if return_nn:
            nearest_out.append(
                torch.as_tensor(target, dtype=dtype, device=device)[idx_tensor]
            )
    result = KNN(
        torch.stack(distances_out),
        torch.stack(indices_out),
        torch.stack(nearest_out) if return_nn else None,
    )
    return result
