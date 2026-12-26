"""Classic 3D Gaussian tile rasterizer using device-generic PyTorch ops.

The equations follow the gsplat 1.5.3 classic pinhole path used by the A100
companion: 3.33-sigma bounds, 16x16 tiles, depth order inside each tile,
alpha=min(opacity*exp(-0.5 sigma), 0.999), front-to-back compositing, and an
un-normalized depth channel divided by accumulated alpha. No gradients are used.
"""

from __future__ import annotations

import math
import os
from dataclasses import dataclass

import torch


@dataclass(frozen=True)
class Rendering:
    color: torch.Tensor
    depth: torch.Tensor
    alpha: torch.Tensor
    tile_intersections: int
    tile_peak: int
    visible_gaussians: int


def _quat_to_rotmat(quats: torch.Tensor) -> torch.Tensor:
    quats = torch.nn.functional.normalize(quats, p=2, dim=-1)
    w, x, y, z = torch.unbind(quats, dim=-1)
    return torch.stack(
        (
            1 - 2 * (y * y + z * z),
            2 * (x * y - w * z),
            2 * (x * z + w * y),
            2 * (x * y + w * z),
            1 - 2 * (x * x + z * z),
            2 * (y * z - w * x),
            2 * (x * z - w * y),
            2 * (y * z + w * x),
            1 - 2 * (x * x + y * y),
        ),
        dim=-1,
    ).reshape(quats.shape[:-1] + (3, 3))


def _covariance(quats: torch.Tensor, scales: torch.Tensor) -> torch.Tensor:
    rotation = _quat_to_rotmat(quats)
    matrix = rotation * scales[..., None, :]
    return matrix @ matrix.transpose(-1, -2)


def _project(
    means: torch.Tensor,
    covariances: torch.Tensor,
    extrinsic: torch.Tensor,
    intrinsic: torch.Tensor,
    width: int,
    height: int,
    eps2d: float,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    rotation = extrinsic[:3, :3]
    translation = extrinsic[:3, 3]
    means_c = means @ rotation.T + translation
    covars_c = rotation @ covariances @ rotation.T

    tx, ty, tz = torch.unbind(means_c, dim=-1)
    tz2 = tz.square()
    fx, fy = intrinsic[0, 0], intrinsic[1, 1]
    cx, cy = intrinsic[0, 2], intrinsic[1, 2]
    tan_fovx = 0.5 * width / fx
    tan_fovy = 0.5 * height / fy
    lim_x_pos = (width - cx) / fx + 0.3 * tan_fovx
    lim_x_neg = cx / fx + 0.3 * tan_fovx
    lim_y_pos = (height - cy) / fy + 0.3 * tan_fovy
    lim_y_neg = cy / fy + 0.3 * tan_fovy
    tx = tz * torch.clamp(tx / tz, min=-lim_x_neg, max=lim_x_pos)
    ty = tz * torch.clamp(ty / tz, min=-lim_y_neg, max=lim_y_pos)

    zero = torch.zeros_like(tz)
    jacobian = torch.stack(
        (fx / tz, zero, -fx * tx / tz2, zero, fy / tz, -fy * ty / tz2),
        dim=-1,
    ).reshape((-1, 2, 3))
    covars2d = jacobian @ covars_c @ jacobian.transpose(-1, -2)
    means2d = torch.stack(
        (fx * means_c[:, 0] / tz + cx, fy * means_c[:, 1] / tz + cy), dim=-1
    )

    covars2d = covars2d + torch.eye(2, device=means.device, dtype=means.dtype) * eps2d
    det = (
        covars2d[:, 0, 0] * covars2d[:, 1, 1] - covars2d[:, 0, 1] * covars2d[:, 1, 0]
    ).clamp(min=1e-10)
    conics = torch.stack(
        (
            covars2d[:, 1, 1] / det,
            -(covars2d[:, 0, 1] + covars2d[:, 1, 0]) / (2.0 * det),
            covars2d[:, 0, 0] / det,
        ),
        dim=-1,
    )
    radius = torch.stack(
        (
            torch.ceil(3.33 * torch.sqrt(covars2d[:, 0, 0])),
            torch.ceil(3.33 * torch.sqrt(covars2d[:, 1, 1])),
        ),
        dim=-1,
    )
    depths = means_c[:, 2]
    valid = (det > 0) & (depths > 0.01) & (depths < 1e10)
    inside = (
        (means2d[:, 0] + radius[:, 0] > 0)
        & (means2d[:, 0] - radius[:, 0] < width)
        & (means2d[:, 1] + radius[:, 1] > 0)
        & (means2d[:, 1] - radius[:, 1] < height)
    )
    return means2d, depths, conics, radius, valid & inside


@torch.no_grad()
def render(
    means: torch.Tensor,
    quaternions: torch.Tensor,
    scales: torch.Tensor,
    opacities: torch.Tensor,
    colors: torch.Tensor,
    extrinsic: torch.Tensor,
    intrinsic: torch.Tensor,
    width: int,
    height: int,
    eps2d: float = 0.0,
    tile_size: int = 16,
    tile_batch: int | None = None,
    gaussian_chunk: int | None = None,
) -> Rendering:
    if means.ndim != 2 or means.shape[1] != 3:
        raise ValueError(f"means must be [N,3], got {tuple(means.shape)}")
    covariances = _covariance(quaternions, scales)
    means2d, depths, conics, radii, visible_mask = _project(
        means, covariances, extrinsic, intrinsic, width, height, eps2d
    )
    del covariances
    visible_ids = torch.nonzero(visible_mask, as_tuple=False).flatten()
    visible = visible_ids.numel()
    if visible == 0:
        shape = (3, height, width)
        return Rendering(
            torch.zeros(shape, device=means.device),
            torch.zeros((1, height, width), device=means.device),
            torch.zeros((1, height, width), device=means.device),
            0,
            0,
            0,
        )

    means2d = means2d[visible_ids]
    depths = depths[visible_ids]
    conics = conics[visible_ids]
    radii = radii[visible_ids]
    opacity_v = opacities[visible_ids]
    color_v = torch.cat((colors[visible_ids], depths[:, None]), dim=-1)

    tile_width = math.ceil(width / tile_size)
    tile_height = math.ceil(height / tile_size)
    tile_min = torch.floor((means2d - radii) / tile_size).to(torch.int64)
    tile_max = torch.ceil((means2d + radii) / tile_size).to(torch.int64)
    lower = torch.zeros(2, dtype=torch.int64, device=means.device)
    upper = torch.tensor(
        (tile_width - 1, tile_height - 1), dtype=torch.int64, device=means.device
    )
    tile_min = torch.maximum(torch.minimum(tile_min, upper), lower)
    tile_max = torch.minimum(
        tile_max, torch.tensor((tile_width, tile_height), device=means.device)
    )
    tile_max = torch.maximum(tile_max, tile_min + 1)
    spans = (tile_max - tile_min).clamp(min=0)
    counts = spans[:, 0] * spans[:, 1]
    total = int(counts.sum().item())
    if total > 250_000_000:
        raise RuntimeError(
            f"unsafe tile intersection count {total}; inspect oversized splats"
        )

    gaussian_ids = torch.repeat_interleave(
        torch.arange(visible, device=means.device), counts
    )
    starts_per_gaussian = torch.repeat_interleave(
        torch.cumsum(counts, 0) - counts, counts
    )
    local = torch.arange(total, device=means.device) - starts_per_gaussian
    del starts_per_gaussian
    local_x = local % spans[gaussian_ids, 0]
    local_y = local // spans[gaussian_ids, 0]
    tile_ids = (
        (tile_min[gaussian_ids, 1] + local_y) * tile_width
        + tile_min[gaussian_ids, 0]
        + local_x
    )
    del local, local_x, local_y

    # Match gsplat's int64 key: tile id in the high bits, positive-float
    # depth bits in the low 32 bits. Positive float bit patterns are monotonic.
    depth_bits = depths[gaussian_ids].view(torch.int32).to(torch.int64) & 0xFFFFFFFF
    sort_key = (tile_ids.to(torch.int64) << 32) | depth_bits
    sort_order = torch.argsort(sort_key)
    gaussian_ids = gaussian_ids[sort_order]
    tile_ids = tile_ids[sort_order]
    del depth_bits, sort_key, sort_order

    counts_tile = torch.bincount(tile_ids, minlength=tile_width * tile_height)
    starts = torch.cumsum(counts_tile, 0) - counts_tile
    peak = int(counts_tile.max().item())
    tile_batch = int(os.environ.get("SHARP_TILE_BATCH", tile_batch or 4))
    gaussian_chunk = int(os.environ.get("SHARP_GAUSSIAN_CHUNK", gaussian_chunk or 256))

    render_map = torch.zeros(
        (height, width, 4), device=means.device, dtype=colors.dtype
    )
    alpha_map = torch.zeros((height, width, 1), device=means.device, dtype=colors.dtype)
    pixel_offset = torch.arange(tile_size * tile_size, device=means.device)
    pixel_dx = (pixel_offset % tile_size).to(torch.int64)
    pixel_dy = (pixel_offset // tile_size).to(torch.int64)

    for tile_start in range(0, tile_width * tile_height, tile_batch):
        tile_stop = min(tile_start + tile_batch, tile_width * tile_height)
        tiles = tile_stop - tile_start
        active_counts = counts_tile[tile_start:tile_stop]
        active_tiles = torch.arange(tile_start, tile_stop, device=means.device)
        px = (active_tiles % tile_width)[:, None] * tile_size + pixel_dx[None, :]
        py = (active_tiles // tile_width)[:, None] * tile_size + pixel_dy[None, :]
        pixel_valid = (px < width) & (py < height)
        transmittance = torch.ones(
            (tiles, tile_size * tile_size), device=means.device, dtype=colors.dtype
        )
        accumulator = torch.zeros(
            (tiles, tile_size * tile_size, 4), device=means.device, dtype=colors.dtype
        )
        alpha_sum = torch.zeros(
            (tiles, tile_size * tile_size, 1), device=means.device, dtype=colors.dtype
        )

        for chunk_start in range(0, peak, gaussian_chunk):
            if bool((transmittance < 1e-5).all()):
                break
            offsets = (
                torch.arange(gaussian_chunk, device=means.device)[None, :] + chunk_start
            )
            active = offsets < active_counts[:, None]
            positions = (starts[tile_start:tile_stop, None] + offsets).clamp(
                max=total - 1
            )
            gids = gaussian_ids[positions]

            dx = px[:, None, :].to(colors.dtype) + 0.5 - means2d[gids, 0][..., None]
            dy = py[:, None, :].to(colors.dtype) + 0.5 - means2d[gids, 1][..., None]
            conic = conics[gids]
            sigma = (
                0.5
                * (
                    conic[..., 0, None] * dx.square()
                    + conic[..., 2, None] * dy.square()
                )
                + conic[..., 1, None] * dx * dy
            )
            alpha = torch.clamp_max(
                opacity_v[gids][..., None] * torch.exp(-sigma), 0.999
            )
            alpha = torch.where(
                active[..., None] & pixel_valid[:, None, :],
                alpha,
                torch.zeros_like(alpha),
            )

            remaining = torch.cumprod(1.0 - alpha, dim=1)
            previous = torch.ones_like(alpha)
            previous[:, 1:, :] = remaining[:, :-1, :]
            weight = alpha * previous * transmittance[:, None, :]
            # The Gaussian axis precedes the per-pixel axis in weight:
            # [tiles, chunk, pixels, 1]. Keep colors as [tiles, chunk, 1, 4].
            accumulator = accumulator + torch.sum(
                weight[..., None] * color_v[gids][:, :, None, :], dim=1
            )
            alpha_sum = alpha_sum + torch.sum(weight[..., None], dim=1)
            transmittance = transmittance * remaining[:, -1, :]

        flat = (py * width + px).reshape(-1)
        flat_valid = pixel_valid.reshape(-1)
        render_map.reshape(-1, 4)[flat[flat_valid]] = accumulator.reshape(-1, 4)[
            flat_valid
        ]
        alpha_map.reshape(-1, 1)[flat[flat_valid]] = alpha_sum.reshape(-1, 1)[
            flat_valid
        ]

    color = render_map[..., :3].permute(2, 0, 1).unsqueeze(0)
    depth = (
        (render_map[..., 3:4] / alpha_map.clamp(min=1e-8)).permute(2, 0, 1).unsqueeze(0)
    )
    alpha = alpha_map.permute(2, 0, 1).unsqueeze(0)
    return Rendering(color, depth, alpha, total, peak, visible)
