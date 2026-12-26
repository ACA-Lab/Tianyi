"""Exact torch_scatter.scatter_mean/scatter_add replacement."""

from __future__ import annotations

import torch

__version__ = "2.1.2+m157-mlu-compat"


def _fast_bcn(src, index, dim, dim_size, mean, out):
    if src.dim() != 3 or index.dim() != 3 or index.shape[1] != 1 or dim not in (-1, 2):
        return None
    if src.shape[0] != index.shape[0] or src.shape[2] != index.shape[2]:
        return None
    batch, channels, _ = src.shape
    if dim_size is None:
        dim_size = (
            int(out.shape[2])
            if out is not None
            else (int(index.max().item()) + 1 if index.numel() else 0)
        )
    result = src.new_zeros((batch, channels, dim_size))
    for b in range(batch):
        flat = index[b, 0].to(torch.int64)
        result[b].index_add_(1, flat, src[b])
        if mean:
            counts = torch.bincount(flat, minlength=dim_size).to(result.dtype)
            result[b] /= counts.clamp_min(1).unsqueeze(0)
    if out is not None:
        if tuple(out.shape) != tuple(result.shape):
            raise RuntimeError(f"out shape {tuple(out.shape)} != {tuple(result.shape)}")
        out.copy_(result)
        return out
    return result


def _generic(src, index, dim, dim_size, mean, out):
    dim = dim if dim >= 0 else dim + src.dim()
    if dim_size is None:
        dim_size = (
            int(out.shape[dim])
            if out is not None
            else (int(index.max().item()) + 1 if index.numel() else 0)
        )
    shape = list(src.shape)
    shape[dim] = dim_size
    index = index.expand_as(src).to(torch.int64)
    moved_src = src.movedim(dim, -1).reshape(-1, src.shape[dim])
    moved_idx = index.movedim(dim, -1).reshape(-1, src.shape[dim])
    moved_out = torch.zeros(
        (moved_src.shape[0], dim_size), dtype=src.dtype, device=src.device
    )
    for row in range(moved_src.shape[0]):
        moved_out[row].index_add_(0, moved_idx[row], moved_src[row])
    if mean:
        counts = torch.zeros(
            (moved_idx.shape[0], dim_size), dtype=src.dtype, device=src.device
        )
        for row in range(moved_idx.shape[0]):
            counts[row].index_add_(0, moved_idx[row], torch.ones_like(moved_src[row]))
        moved_out /= counts.clamp_min(1)
    result = moved_out.reshape(
        *[src.shape[i] for i in range(src.dim()) if i != dim], dim_size
    ).movedim(-1, dim)
    if out is not None:
        out.copy_(result)
        return out
    return result


def scatter_add(src, index, dim=-1, out=None, dim_size=None, fill_value=0):
    if fill_value not in (0, 0.0):
        raise NotImplementedError("nonzero fill_value is not used by TripoSF")
    result = _fast_bcn(src, index, dim, dim_size, False, out)
    return (
        result
        if result is not None
        else _generic(src, index, dim, dim_size, False, out)
    )


def scatter_mean(src, index, dim=-1, out=None, dim_size=None, fill_value=0):
    if fill_value not in (0, 0.0):
        raise NotImplementedError("nonzero fill_value is not used by TripoSF")
    result = _fast_bcn(src, index, dim, dim_size, True, out)
    return (
        result if result is not None else _generic(src, index, dim, dim_size, True, out)
    )


__all__ = ["scatter_add", "scatter_mean"]
