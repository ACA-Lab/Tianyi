"""Look up active voxels and interpolate material attributes on the CPU."""

import numpy as np
import torch


def linear_keys(x, w, h, d):
    b, i, j, k = x.T
    return ((b * w + i) * h + j) * d + k


def index_voxels(x, w, h, d):
    y = linear_keys(x, w, h, d)
    order = np.argsort(y, kind="stable")
    return y[order], order


def lookup_voxels(idx, x, w, h, d):
    y, o = idx
    q = linear_keys(x, w, h, d)
    valid = np.all((x[:, 1:] >= 0) & (x[:, 1:] < [w, h, d]), axis=1)
    i = np.minimum(np.searchsorted(y, q), len(y) - 1)
    return np.where(valid & (y[i] == q), o[i], -1)


def insert_3d_idx_as_val(keys, values, coords, width, height, depth):
    x = coords.detach().cpu().numpy().astype(np.int64)
    assert len(x) < keys.numel() and x.shape[1] == 4
    keys._voxel_index = index_voxels(x, width, height, depth)


def lookup_3d(keys, values, coords, width, height, depth):
    x = coords.detach().cpu().numpy().astype(np.int64)
    a = lookup_voxels(keys._voxel_index, x, width, height, depth)
    return torch.from_numpy(a.astype(np.uint32)).to(coords.device)


def grid_sample_3d(feats, coords, shape, grid, mode="trilinear"):
    assert mode == "trilinear" and feats.dtype == grid.dtype == torch.float32
    _, c, w, h, d = shape[-5:]
    f = feats.detach().cpu().numpy()
    x = coords.detach().cpu().numpy().astype(np.int64)
    tab = index_voxels(x, w, h, d)
    assert (np.diff(tab[0]) > 0).all()
    a = grid.detach().cpu().numpy()
    out = np.empty((*a.shape[:2], c), dtype=np.float32)
    for b, block in enumerate(a):
        for st in range(0, len(block), 131072):
            q = block[st : st + 131072]
            loc = np.empty((len(q), 4), np.int64)
            loc[:, 0] = b
            base = np.floor(q - 0.5).astype(np.int64)
            total = np.zeros(len(q), np.float32)
            parts = []
            for k in range(8):
                loc[:, 1:] = base + [k & 1, (k >> 1) & 1, k >> 2]
                t = lookup_voxels(tab, loc, w, h, d)
                dx, dy, dz = (1.0 - np.abs(q - loc[:, 1:].astype(np.float32) - 0.5)).T
                xy = np.where(t >= 0, dx * dy, np.float32(0))
                # Round each multiply-add once, as in the FP32 interpolation kernel.
                total = (total.astype(np.float64) + xy.astype(np.float64) * dz).astype(
                    np.float32
                )
                parts.append((np.maximum(t, 0), xy * dz))
            z = out[b, st : st + len(q)]
            z.fill(0)
            den = np.maximum(total, np.float32(1e-12))
            for t, u in parts:
                z[:] = (
                    z.astype(np.float64) + f[t].astype(np.float64) * (u / den)[:, None]
                ).astype(np.float32)
    return torch.from_numpy(out).to(feats.device)
