"""Use native MLU grid sampling with explicit border coordinates."""

import torch
from torch.nn import functional as F


def clamp_axis(axis: torch.Tensor, length: int, align_corners: bool, nan_at_end: bool):
    low = -1.0
    high = 1.0
    if not align_corners:
        low += 1.0 / float(length)
        high -= 1.0 / float(length)
    nan_value = high if nan_at_end else low
    return torch.where(torch.isnan(axis), torch.full_like(axis, nan_value), axis).clamp(
        low, high
    )


def grid_sample(
    image: torch.Tensor,
    grid: torch.Tensor,
    padding_mode: str = "border",
    align_corners: bool = False,
):
    if padding_mode != "border" or image.device.type != "mlu":
        return F.grid_sample(
            image, grid, padding_mode=padding_mode, align_corners=align_corners
        )

    volume = image.dim() == 5
    x = clamp_axis(grid[..., 0], image.size(-1), align_corners, volume)
    y = clamp_axis(grid[..., 1], image.size(-2), align_corners, volume)
    if volume:
        z = clamp_axis(grid[..., 2], image.size(-3), align_corners, True)
        grid = torch.stack((x, y, z), dim=-1)
    else:
        grid = torch.stack((x, y), dim=-1)
    return F.grid_sample(image, grid, padding_mode="zeros", align_corners=align_corners)
