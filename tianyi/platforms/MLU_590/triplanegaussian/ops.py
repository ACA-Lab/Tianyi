"""Portable kernel for the original Snowflake point-rasterizer contract."""

import torch


def grouping_operation(features, indices):
    batch, channels, _ = features.shape
    flat = indices.long().reshape(batch, -1)
    gathered = torch.gather(features, 2, flat.unsqueeze(1).expand(-1, channels, -1))
    return gathered.reshape(batch, channels, *indices.shape[1:])


def outside_pointcloud_route(*args, **kwargs):
    raise RuntimeError("This operator is unavailable in the point cloud inference path")


def rasterize_one_point_per_pixel(projected, image_size, radius):
    """Return packed point IDs using PyTorch3D's naive disk and depth rules."""
    if projected.shape[0] != 1 or projected.shape[2] != 3:
        raise ValueError("GSO10 rasterizer requires one unpadded cloud")
    height, width = image_size
    if (height, width) != (252, 252) or radius != 0.0075:
        raise ValueError("Unexpected GSO10 rasterizer parameters")
    x, y, z = projected[0].unbind(-1)
    half = width / 2
    # Pixel p is sampled at NDC 1 - (p + 0.5) / half.
    # The disk radius is under one pixel, so only floor and ceil are candidates.
    x0 = ((1 - x) * half - 0.5).floor().long()
    y0 = ((1 - y) * half - 0.5).floor().long()
    point_ids = torch.arange(x.numel(), device=x.device)
    px = torch.stack((x0, x0 + 1, x0, x0 + 1), dim=-1)
    py = torch.stack((y0, y0, y0 + 1, y0 + 1), dim=-1)
    # Match PixToNonSquareNdc after the CUDA kernel reverses pixel axes.
    dx = ((2 * (width - 1 - px) + 1 - width) / width) - x[:, None]
    dy = ((2 * (height - 1 - py) + 1 - height) / height) - y[:, None]
    inside = (
        (px >= 0)
        & (px < width)
        & (py >= 0)
        & (py < height)
        & (z[:, None] >= 0)
        & (dx.square() + dy.square() < radius**2)
    )
    sentinel = height * width
    pixels = torch.where(inside, py * width + px, sentinel).flatten()
    depths = z[:, None].expand_as(px).flatten()
    pixel_depth = z.new_full((sentinel + 1,), float("inf"))
    pixel_depth.scatter_reduce_(0, pixels, depths, reduce="amin")
    ids = point_ids[:, None].expand_as(px).flatten()
    visible = inside.flatten() & (depths == pixel_depth.gather(0, pixels))
    candidates = torch.where(visible, ids, x.numel())
    nearest = point_ids.new_full((sentinel + 1,), x.numel())
    nearest.scatter_reduce_(0, pixels, candidates, reduce="amin")
    nearest = nearest[:-1]
    return torch.where(nearest == x.numel(), -1, nearest).view(1, height, width, 1)
