"""Apply the LHM voxel grid's border padding with the MLU 5D sampler."""

import torch
from torch.nn import functional as F


def grid_sample_3d_border(volume, grid):
    depth, height, width = volume.shape[-3:]
    scale = torch.tensor(
        [(width - 1) / width, (height - 1) / height, (depth - 1) / depth],
        dtype=torch.float64,
    ).to(grid)
    # Map clamped corner-aligned coordinates to half-pixel coordinates.
    return F.grid_sample(
        volume,
        grid.clamp(-1, 1) * scale,
        mode="bilinear",
        padding_mode="zeros",
        align_corners=False,
    )
