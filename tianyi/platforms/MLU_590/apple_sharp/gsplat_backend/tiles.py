"""Dense gsplat 1.5.3 tile count, scan, key emission, stable sort, and offsets."""

import sys
from math import prod

import torch

from .contract import check_tensors
from .emission import expand_prefix_indices

if sys.byteorder != "little":
    raise RuntimeError("The pinned AMD64 image uses little-endian tile key storage")


@torch.no_grad()
def intersect_tile(
    means2d,
    radii,
    depths,
    image_ids,
    gaussian_ids,
    n_images,
    tile_size,
    tile_width,
    tile_height,
    sort,
    segmented,
):
    if image_ids is not None or gaussian_ids is not None or segmented:
        raise ValueError("Expected dense unsegmented tile intersections")
    if means2d.ndim < 3 or min(tile_size, tile_width, tile_height, n_images) <= 0:
        raise ValueError("Invalid tile layout")
    shape = means2d.shape
    n = shape[-2]
    if prod(shape[:-2]) != n_images:
        raise ValueError("Image count disagrees with dense input")
    check_tensors(
        means2d,
        (
            ("means2d", means2d, torch.float32, shape[:-1] + (2,)),
            ("radii", radii, torch.int32, shape),
            ("depths", depths, torch.float32, shape[:-1]),
        ),
    )
    tile_count = tile_width * tile_height
    tile_bits = tile_count.bit_length()
    if n_images.bit_length() + tile_bits > 31 or n_images * n > 2**31 - 1:
        raise ValueError("Tile key or flattened ID exceeds M000155 dense index range")

    centers = means2d.reshape(-1, 2) / tile_size
    reach = radii.reshape(-1, 2).to(torch.float32) / tile_size
    lower = (centers - reach).floor()
    upper = (centers + reach).ceil()
    min_x = lower[:, 0].clamp(0, tile_width).to(torch.int32)
    min_y = lower[:, 1].clamp(0, tile_height).to(torch.int32)
    span_x = upper[:, 0].clamp(0, tile_width).to(torch.int32) - min_x
    span_y = upper[:, 1].clamp(0, tile_height).to(torch.int32) - min_y
    counts = torch.where((reach > 0).all(dim=-1), span_x * span_y, 0)
    prefix = torch.cumsum(counts, dim=0, dtype=torch.int64)
    total = int(prefix[-1]) if prefix.numel() else 0  # Original host allocation size.
    if total > 2**31 - 1:
        raise OverflowError("Int32 tile offset capacity exceeded")
    if total == 0:
        return (
            counts.reshape(shape[:-1]),
            depths.new_empty(0, dtype=torch.int64),
            radii.new_empty(0),
        )

    ids = expand_prefix_indices(prefix, total)
    within = torch.arange(total, device=depths.device) - (prefix - counts)[ids]
    x = min_x[ids] + within.remainder(span_x[ids])
    y = min_y[ids] + torch.div(within, span_x[ids], rounding_mode="floor")
    image = torch.div(ids, n, rounding_mode="floor")
    hi = (image * (1 << tile_bits) + y * tile_width + x).to(torch.int32)
    lo = depths.contiguous().view(torch.int32).reshape(-1)[ids]
    if sort:
        # Stable lexicographic sort of the unsigned low word and the high word.
        # Work on int32 ranks and preserve the exact int64 key bytes for the wrapper.
        unsigned_rank = lo ^ lo.new_tensor(torch.iinfo(torch.int32).min)
        depth_order = torch.sort(unsigned_rank, stable=True).indices
        tile_order = torch.sort(hi[depth_order], stable=True).indices
        order = depth_order[tile_order]
        lo, hi, ids = lo[order], hi[order], ids[order]
    keys = torch.stack((lo, hi), dim=-1).view(torch.int64).reshape(-1)
    return counts.reshape(shape[:-1]), keys, ids.to(torch.int32)


@torch.no_grad()
def intersect_offset(isect_ids, n_images, tile_width, tile_height):
    if (
        isect_ids.dtype != torch.int64
        or isect_ids.ndim != 1
        or min(n_images, tile_width, tile_height) <= 0
    ):
        raise ValueError(
            "Expected one-dimensional int64 sorted keys and a nonempty tile grid"
        )
    tiles = tile_width * tile_height
    shape = (n_images, tile_height, tile_width)
    if not isect_ids.numel():
        return isect_ids.new_zeros(shape, dtype=torch.int32)
    bits = tiles.bit_length()
    hi = isect_ids.contiguous().view(torch.int32).reshape(-1, 2)[:, 1].contiguous()
    labels, histogram = torch.unique_consecutive(hi, return_counts=True)
    images = torch.div(labels, 1 << bits, rounding_mode="floor")
    flattened_tiles = (images * tiles + labels.remainder(1 << bits)).to(torch.int64)
    counts = isect_ids.new_zeros(n_images * tiles)
    counts.index_copy_(0, flattened_tiles, histogram)
    return (counts.cumsum(dim=0) - counts).reshape(shape).to(torch.int32)
