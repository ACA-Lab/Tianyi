"""Preserve border grid sampling through MLU clamp plus native zero sampler."""

import torch
import torch.nn.functional as F

CALLS = []


def grid_sample_border(input, grid, align_corners):
    assert input.device.type == grid.device.type == "mlu"
    assert input.ndim == 4 and grid.shape[-1] == 2
    limits = [1.0 if align_corners else (n - 1) / n for n in reversed(input.shape[2:])]
    bound = grid.new_tensor(limits)
    clipped = torch.maximum(torch.minimum(grid, bound), -bound)
    out = F.grid_sample(
        input,
        clipped,
        mode="bilinear",
        padding_mode="zeros",
        align_corners=align_corners,
    )
    CALLS.append(
        dict(
            input_shape=list(input.shape),
            grid_shape=list(grid.shape),
            dtype=str(input.dtype),
            device=str(out.device),
            align_corners=align_corners,
        )
    )
    return out
