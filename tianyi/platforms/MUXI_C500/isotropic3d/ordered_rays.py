"""Numerically stable ordering for the sorted samples in the NerfAcc renderer."""

import torch


class _RaySum(torch.autograd.Function):
    """Reduce each ray within its own segment, keeping the original dtype."""

    @staticmethod
    def forward(ctx, samples, indices, count):
        ctx.save_for_backward(indices)
        if not indices.numel():
            return samples.new_zeros((count, samples.size(1)))
        boundaries = torch.arange(count + 1, device=indices.device, dtype=indices.dtype)
        offsets = torch.searchsorted(indices.contiguous(), boundaries)
        return torch.segment_reduce(samples, "sum", offsets=offsets, axis=0)

    @staticmethod
    def backward(ctx, grad):
        (indices,) = ctx.saved_tensors
        return grad.index_select(0, indices), None, None


def accumulate_along_rays(weights, values=None, ray_indices=None, n_rays=None):
    """Same weighted sum as nerfacc 0.5.2, including empty rays."""
    src = weights[..., None] if values is None else weights[..., None] * values
    if ray_indices is None:
        return src.sum(dim=-2)
    if (ray_indices[1:] < ray_indices[:-1]).any():
        order = torch.argsort(ray_indices, stable=True)
        ray_indices = ray_indices[order]
        src = src[order]
    return _RaySum.apply(src, ray_indices, n_rays)
