"""Gaussian splatting with PyTorch operators supported by MLU."""

from typing import NamedTuple

import torch
from torch import Tensor

BLOCK_X = 16
BLOCK_Y = 16
SH_C0 = 0.28209479177387814
SH_C1 = 0.4886025119029199
SH_C2 = (
    1.0925484305920792,
    -1.0925484305920792,
    0.31539156525252005,
    -1.0925484305920792,
    0.5462742152960396,
)
SH_C3 = (
    -0.5900435899266435,
    2.890611442640554,
    -0.4570457994644658,
    0.3731763325901154,
    -0.4570457994644658,
    1.445305721320277,
    -0.5900435899266435,
)


def _sh_color(means: Tensor, campos: Tensor, shs: Tensor, degree: int) -> Tensor:
    direction = means - campos[None, :]
    direction = direction / direction.norm(dim=-1, keepdim=True)
    x, y, z = direction.unbind(-1)
    result = SH_C0 * shs[:, 0]
    if degree > 0:
        result = (
            result
            - SH_C1 * x[:, None] * shs[:, 1]
            + SH_C1 * y[:, None] * shs[:, 2]
            - SH_C1 * z[:, None] * shs[:, 3]
        )
    if degree > 1:
        zz, xx, yy = z * z, x * x, y * y
        zx, xy, zy = z * x, x * y, z * y
        result = result + SH_C2[0] * zx[:, None] * shs[:, 4]
        result = result + SH_C2[1] * xy[:, None] * shs[:, 5]
        result = result + SH_C2[2] * (2 * yy - zz - xx)[:, None] * shs[:, 6]
        result = result + SH_C2[3] * zy[:, None] * shs[:, 7]
        result = result + SH_C2[4] * (zz - xx)[:, None] * shs[:, 8]
    if degree > 2:
        result = result + SH_C3[0] * (x * (3 * zz - xx))[:, None] * shs[:, 9]
        result = result + SH_C3[1] * (zx * y)[:, None] * shs[:, 10]
        result = result + SH_C3[2] * (x * (4 * yy - zz - xx))[:, None] * shs[:, 11]
        result = (
            result + SH_C3[3] * (y * (2 * yy - 3 * zz - 3 * xx))[:, None] * shs[:, 12]
        )
        result = result + SH_C3[4] * (z * (4 * yy - zz - xx))[:, None] * shs[:, 13]
        result = result + SH_C3[5] * (z * (zz - xx))[:, None] * shs[:, 14]
        result = result + SH_C3[6] * (z * (zz - 3 * xx))[:, None] * shs[:, 15]
    return torch.clamp(result + 0.5, min=0.0)


def _rows(matrix: Tensor, x: Tensor, y: Tensor, z: Tensor) -> Tensor:
    flat = matrix.contiguous().view(-1)
    return torch.stack(
        (
            flat[0] * x + flat[4] * y + flat[8] * z + flat[12],
            flat[1] * x + flat[5] * y + flat[9] * z + flat[13],
            flat[2] * x + flat[6] * y + flat[10] * z + flat[14],
            flat[3] * x + flat[7] * y + flat[11] * z + flat[15],
        ),
        dim=-1,
    )


def _composite_tile(
    color: Tensor,
    transmittance: Tensor,
    done: Tensor,
    pixel_x: Tensor,
    pixel_y: Tensor,
    points: Tensor,
    conic: Tensor,
    opacity: Tensor,
    rgb: Tensor,
    entry_ids: Tensor,
    chunk_entries: int,
):
    total = entry_ids.numel()
    for base in range(0, total, chunk_entries):
        ids = entry_ids[base : base + chunk_entries]
        p = points[ids]
        c = conic[ids]
        dx = p[:, 0, None] - pixel_x[None, :]
        dy = p[:, 1, None] - pixel_y[None, :]
        power = (
            -0.5 * (c[:, 0, None] * dx * dx + c[:, 2, None] * dy * dy)
            - c[:, 1, None] * dx * dy
        )
        alpha = torch.clamp(opacity[ids, None] * torch.exp(power), max=0.99)
        alpha = torch.where(power > 0.0, torch.zeros_like(alpha), alpha)
        alpha = torch.where(alpha < (1.0 / 255.0), torch.zeros_like(alpha), alpha)

        products = torch.cumprod(1.0 - alpha, dim=0)
        before = torch.empty_like(alpha)
        before[0] = transmittance
        if alpha.shape[0] > 1:
            before[1:] = transmittance[None, :] * products[:-1]
        crossing = before * (1.0 - alpha) < 1e-4
        crossed = crossing.any(dim=0)
        first = torch.argmax(crossing.to(torch.int32), dim=0)
        index = torch.arange(alpha.shape[0], device=alpha.device)[:, None]
        active = (~done[None, :]) & ((~crossed[None, :]) | (index < first[None, :]))
        weights = torch.where(active, alpha * before, torch.zeros_like(alpha))
        for channel in range(3):
            color[:, channel] += (weights * rgb[ids, channel, None]).sum(dim=0)

        prior_product = torch.where(
            first > 0,
            products[
                torch.clamp(first - 1, min=0),
                torch.arange(first.numel(), device=first.device),
            ],
            torch.ones_like(transmittance),
        )
        next_t = torch.where(
            done,
            transmittance,
            torch.where(
                crossed, transmittance * prior_product, transmittance * products[-1]
            ),
        )
        transmittance.copy_(next_t)
        done.copy_(done | crossed)
        if bool(done.all().item()):
            break


class GaussianRasterizationSettings(NamedTuple):
    image_height: int
    image_width: int
    tanfovx: float
    tanfovy: float
    bg: Tensor
    scale_modifier: float
    viewmatrix: Tensor
    projmatrix: Tensor
    sh_degree: int
    campos: Tensor
    prefiltered: bool
    debug: bool


class GaussianRasterizer:
    def __init__(self, settings: GaussianRasterizationSettings):
        self.settings = settings

    def __call__(self, means3D, means2D, shs, colors_precomp, opacities, cov3D_precomp):
        return rasterize(
            self.settings,
            means3D,
            shs,
            colors_precomp,
            opacities.flatten(),
            cov3D_precomp,
        )


@torch.no_grad()
def rasterize(
    settings: GaussianRasterizationSettings,
    means3d: Tensor,
    shs: Tensor | None,
    colors_precomp: Tensor | None,
    opacities: Tensor,
    cov3d_precomp: Tensor,
) -> tuple[Tensor, Tensor]:
    image_height, image_width = settings.image_height, settings.image_width
    tanfovx, tanfovy = settings.tanfovx, settings.tanfovy
    background = settings.bg
    viewmatrix, projmatrix = settings.viewmatrix, settings.projmatrix
    p_count = means3d.shape[0]
    device, dtype = means3d.device, means3d.dtype
    output = background.reshape(3, 1, 1).expand(3, image_height, image_width).clone()
    if p_count == 0:
        return output, torch.empty(0, dtype=torch.int32, device=device)

    x, y, z = means3d.unbind(-1)
    p_hom = _rows(projmatrix, x, y, z)
    p_view = _rows(viewmatrix, x, y, z)[..., :3]
    p_w = 1.0 / (p_hom[:, 3] + 1e-7)
    p_proj = p_hom[:, :3] * p_w[:, None]
    in_frustum = p_view[:, 2] > 0.2
    if settings.prefiltered and not bool(in_frustum.all().item()):
        raise RuntimeError("prefiltered input contains points outside the near frustum")

    focal_x = image_width / (2.0 * tanfovx)
    focal_y = image_height / (2.0 * tanfovy)
    t = p_view.clone()
    txtz, tytz = t[:, 0] / t[:, 2], t[:, 1] / t[:, 2]
    t[:, 0] = torch.clamp(txtz, -1.3 * tanfovx, 1.3 * tanfovx) * t[:, 2]
    t[:, 1] = torch.clamp(tytz, -1.3 * tanfovy, 1.3 * tanfovy) * t[:, 2]
    zero = torch.zeros((p_count,), dtype=dtype, device=device)
    jacobian = torch.stack(
        (
            torch.stack(
                (focal_x / t[:, 2], zero, -focal_x * t[:, 0] / t[:, 2].square()), dim=-1
            ),
            torch.stack(
                (zero, focal_y / t[:, 2], -focal_y * t[:, 1] / t[:, 2].square()), dim=-1
            ),
            torch.stack((zero, zero, zero), dim=-1),
        ),
        dim=1,
    )
    view_flat = viewmatrix.contiguous().view(-1)
    wmat = torch.stack(
        (
            torch.stack((view_flat[0], view_flat[4], view_flat[8])),
            torch.stack((view_flat[1], view_flat[5], view_flat[9])),
            torch.stack((view_flat[2], view_flat[6], view_flat[10])),
        )
    )
    transform = wmat[None] @ jacobian
    raw = cov3d_precomp
    cov3d = torch.stack(
        (
            torch.stack((raw[:, 0], raw[:, 1], raw[:, 2]), dim=-1),
            torch.stack((raw[:, 1], raw[:, 3], raw[:, 4]), dim=-1),
            torch.stack((raw[:, 2], raw[:, 4], raw[:, 5]), dim=-1),
        ),
        dim=-2,
    )
    cov2 = transform.transpose(1, 2) @ cov3d.transpose(1, 2) @ transform
    cov_x, cov_y, cov_z = cov2[:, 0, 0] + 0.3, cov2[:, 0, 1], cov2[:, 1, 1] + 0.3
    det = cov_x * cov_z - cov_y * cov_y
    valid_cov = det != 0.0
    det_inv = 1.0 / det
    conic = torch.stack((cov_z * det_inv, -cov_y * det_inv, cov_x * det_inv), dim=-1)
    mid = 0.5 * (cov_x + cov_z)
    disc = (mid * mid - det).clamp_min(0.1).sqrt()
    lambda1 = mid + disc
    lambda2 = mid - disc
    radii = torch.ceil(3.0 * torch.maximum(lambda1, lambda2).clamp_min(0.0).sqrt()).to(
        torch.int32
    )
    points = torch.stack(
        (
            ((p_proj[:, 0] + 1) * image_width - 1) * 0.5,
            ((p_proj[:, 1] + 1) * image_height - 1) * 0.5,
        ),
        dim=-1,
    )
    rgb = (
        colors_precomp
        if colors_precomp is not None
        else _sh_color(means3d, settings.campos, shs, settings.sh_degree)
    )

    grid_x = (image_width + BLOCK_X - 1) // BLOCK_X
    grid_y = (image_height + BLOCK_Y - 1) // BLOCK_Y
    tile_count = grid_x * grid_y
    rect_min_x = (
        torch.trunc((points[:, 0] - radii) / BLOCK_X).to(torch.int32).clamp(0, grid_x)
    )
    rect_max_x = (
        torch.trunc((points[:, 0] + radii + BLOCK_X - 1) / BLOCK_X)
        .to(torch.int32)
        .clamp(0, grid_x)
    )
    rect_min_y = (
        torch.trunc((points[:, 1] - radii) / BLOCK_Y).to(torch.int32).clamp(0, grid_y)
    )
    rect_max_y = (
        torch.trunc((points[:, 1] + radii + BLOCK_Y - 1) / BLOCK_Y)
        .to(torch.int32)
        .clamp(0, grid_y)
    )
    span_x = (rect_max_x - rect_min_x).clamp_min(0)
    span_y = (rect_max_y - rect_min_y).clamp_min(0)
    tile_area = span_x * span_y
    visible = in_frustum & valid_cov & (tile_area > 0)
    radii = torch.where(visible, radii, torch.zeros_like(radii))

    counts = torch.where(visible, tile_area, torch.zeros_like(tile_area))
    cumulative = torch.cumsum(counts.to(torch.int64), dim=0)
    instance_count = int(cumulative[-1].item())
    if instance_count > 32 * 1024 * 1024:
        raise MemoryError(f"Gaussian tile list too large: {instance_count} entries")
    if instance_count == 0:
        return output, radii

    flat_index = torch.arange(instance_count, dtype=torch.int64, device=device)
    gids = torch.searchsorted(cumulative, flat_index, right=True).to(torch.int32)
    previous = cumulative[gids] - counts[gids].to(torch.int64)
    local = (flat_index - previous).to(torch.int32)
    span_x_inst = span_x[gids]
    # Small tile offsets are exactly representable in float32. This avoids
    # the MLU integer division kernel for the tile index calculation.
    local_y = torch.floor(local.float() / span_x_inst.float()).to(torch.int32)
    local_x = local - local_y * span_x_inst
    tiles = (rect_min_y[gids] + local_y) * grid_x + rect_min_x[gids] + local_x
    depth_bits = (
        p_view[:, 2].contiguous().view(torch.int32).to(torch.int64) & 0xFFFFFFFF
    )
    keys = tiles.to(torch.int64) * (1 << 32) + depth_bits[gids]
    order = torch.argsort(keys, stable=True)
    sorted_tiles = tiles[order].to(torch.int64)
    sorted_gids = gids[order]

    boundaries = torch.searchsorted(
        sorted_tiles, torch.arange(tile_count + 1, device=device)
    ).tolist()
    for tile in range(tile_count):
        begin, end = boundaries[tile : tile + 2]
        if begin == end:
            continue
        y0, x0 = (tile // grid_x) * BLOCK_Y, (tile % grid_x) * BLOCK_X
        y1, x1 = min(y0 + BLOCK_Y, image_height), min(x0 + BLOCK_X, image_width)
        yy, xx = torch.meshgrid(
            torch.arange(y0, y1, device=device, dtype=dtype),
            torch.arange(x0, x1, device=device, dtype=dtype),
            indexing="ij",
        )
        color = torch.zeros((xx.numel(), 3), dtype=dtype, device=device)
        transmittance = torch.ones((xx.numel(),), dtype=dtype, device=device)
        done = torch.zeros((xx.numel(),), dtype=torch.bool, device=device)
        _composite_tile(
            color,
            transmittance,
            done,
            xx.reshape(-1),
            yy.reshape(-1),
            points,
            conic,
            opacities,
            rgb,
            sorted_gids[begin:end],
            256,
        )
        tile_color = color + transmittance[:, None] * background[None, :]
        output[:, y0:y1, x0:x1] = tile_color.reshape(y1 - y0, x1 - x0, 3).permute(
            2, 0, 1
        )

    return output, radii
