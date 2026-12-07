"""Dense RGB+D port of gsplat 1.5.3 RasterizeToPixels3DGSFwd.cu."""

from math import prod

import torch

from .contract import ALPHA_THRESHOLD, check_tensors

TILES_PER_GROUP = 512
TRANSMITTANCE_CUTOFF = 1.0e-4
ALPHA_CAP = 0.999


def _rasterize_group(
    group,
    starts,
    lengths,
    gaussian_ids,
    xy,
    conics,
    colors,
    opacities,
    width,
    height,
    tile_size,
    tile_width,
    tile_height,
):
    """Process pixels in parallel and each pixel's candidates in original sorted order."""
    tiles_per_image = tile_width * tile_height
    image = torch.div(group, tiles_per_image, rounding_mode="floor")
    tile = group.remainder(tiles_per_image)
    local = torch.arange(tile_size * tile_size, device=group.device)
    x = (tile.remainder(tile_width) * tile_size)[:, None] + local.remainder(tile_size)
    y = (torch.div(tile, tile_width, rounding_mode="floor") * tile_size)[
        :, None
    ] + torch.div(local, tile_size, rounding_mode="floor")
    inside = (x < width) & (y < height)
    pixel_ids = (image[:, None] * height + y) * width + x
    px, py = x.to(torch.float32) + 0.5, y.to(torch.float32) + 0.5
    trans = xy.new_ones(px.shape)
    rgbd = xy.new_zeros(px.shape + (4,))
    last_id = torch.zeros(px.shape, dtype=torch.int32, device=xy.device)
    live = inside.clone()
    # The caller orders the tiles by length, so the final row bounds this group.
    for step in range(int(lengths[-1])):
        if step and step % 32 == 0 and not bool(live.any()):
            break
        has_candidate = step < lengths
        # Inactive rows read their first in-bounds slot. Their recurrence is masked.
        slot = starts + torch.where(has_candidate, step, 0)
        g = gaussian_ids[slot].to(torch.int64)
        delta_x = xy[g, 0, None] - px
        delta_y = xy[g, 1, None] - py
        c0, c1, c2 = conics[g].unbind(dim=-1)
        sigma = 0.5 * (
            c0[:, None] * delta_x * delta_x + c2[:, None] * delta_y * delta_y
        )
        sigma = sigma + c1[:, None] * delta_x * delta_y
        alpha = (opacities[g, None] * (-sigma).exp()).clamp(max=ALPHA_CAP)
        contributes = (
            live & has_candidate[:, None] & (sigma >= 0) & (alpha >= ALPHA_THRESHOLD)
        )
        next_trans = trans * (1.0 - alpha)
        stop = contributes & (next_trans <= TRANSMITTANCE_CUTOFF)
        take = contributes & ~stop
        visibility = torch.where(take, alpha * trans, 0)
        rgbd = rgbd + torch.where(
            take[..., None], visibility[..., None] * colors[g, None, :], 0
        )
        trans = torch.where(take, next_trans, trans)
        last_id = torch.where(take, slot[:, None].to(torch.int32), last_id)
        live = live & ~stop
    return pixel_ids, inside, image, rgbd, trans, last_id


@torch.no_grad()
def rasterize_to_pixels_3dgs_fwd(
    means2d,
    conics,
    colors,
    opacities,
    backgrounds,
    masks,
    width,
    height,
    tile_size,
    isect_offsets,
    flatten_ids,
):
    if masks is not None or min(width, height, tile_size) <= 0 or means2d.ndim < 3:
        raise ValueError("Expected dense unmasked RGB+D tiles")
    leading = means2d.shape[:-2]
    n = means2d.shape[-2]
    tile_width = (width + tile_size - 1) // tile_size
    tile_height = (height + tile_size - 1) // tile_size
    f32 = torch.float32
    check_tensors(
        means2d,
        (
            ("means2d", means2d, f32, leading + (n, 2)),
            ("conics", conics, f32, leading + (n, 3)),
            ("colors RGB+D", colors, f32, leading + (n, 4)),
            ("opacities", opacities, f32, leading + (n,)),
            (
                "offsets",
                isect_offsets,
                torch.int32,
                leading + (tile_height, tile_width),
            ),
            ("flatten IDs", flatten_ids, torch.int32, (flatten_ids.numel(),)),
        ),
    )
    i = prod(leading)
    background = None
    if backgrounds is not None:
        check_tensors(means2d, (("background", backgrounds, f32, leading + (4,)),))
        background = backgrounds.reshape(i, 4)
    npixels = i * height * width
    output = means2d.new_zeros((npixels, 4))
    if background is not None:
        output.reshape(i, height, width, 4).copy_(background[:, None, None, :])
    alpha_out = means2d.new_zeros(npixels)
    last_out = flatten_ids.new_zeros(npixels)
    if flatten_ids.numel():
        starts = isect_offsets.reshape(-1).to(torch.int64)
        ends = torch.cat((starts[1:], starts.new_tensor([flatten_ids.numel()])))
        lengths = ends - starts
        active = torch.nonzero(lengths > 0, as_tuple=True)[0]
        active = active[torch.sort(lengths[active].to(torch.int32)).indices]
        for group in active.split(TILES_PER_GROUP):
            pixel_id, inside, images, rgbd, t, last = _rasterize_group(
                group,
                starts[group],
                lengths[group],
                flatten_ids,
                means2d.reshape(-1, 2),
                conics.reshape(-1, 3),
                colors.reshape(-1, 4),
                opacities.reshape(-1),
                width,
                height,
                tile_size,
                tile_width,
                tile_height,
            )
            if background is not None:
                rgbd = rgbd + t[..., None] * background[images, None, :]
            dest = pixel_id[inside]
            output.index_copy_(0, dest, rgbd[inside])
            alpha_out.index_copy_(0, dest, (1.0 - t)[inside])
            last_out.index_copy_(0, dest, last[inside])
    return (
        output.reshape(leading + (height, width, 4)),
        alpha_out.reshape(leading + (height, width, 1)),
        last_out.reshape(leading + (height, width)),
    )
