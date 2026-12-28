"""CPU sum/mean for the DROID use of a one-dimensional edge index."""

import torch


def scatter_sum(x, index, dim=-1, dim_size=None):
    dim %= x.ndim
    shape = list(x.shape)
    shape[dim] = dim_size if dim_size is not None else int(index.max()) + 1
    if index.ndim != 1:
        raise ValueError("Expected a flat index of DROID edges")
    return torch.zeros(shape, dtype=x.dtype, device=x.device).index_add_(dim, index, x)


def scatter_mean(x, index, dim=-1, dim_size=None):
    total = scatter_sum(x, index, dim, dim_size)
    shape = [1] * x.ndim
    shape[dim] = total.shape[dim]
    return total / torch.bincount(index, minlength=shape[dim]).clamp_min(1).view(*shape)
