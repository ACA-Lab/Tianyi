"""Expand packed RAVEN sequences without the CUDA Triton kernel."""

import torch


def pnp_repeat(x, repeats, output_size=None, triton_pnp_repeat=False):
    if not x.size(0):
        return x
    counts = repeats.tolist() if torch.is_tensor(repeats) else repeats
    return torch.cat(
        [row.repeat(count, *([1] * (x.ndim - 1))) for row, count in zip(x, counts)]
    )
