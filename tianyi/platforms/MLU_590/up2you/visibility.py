from dataclasses import dataclass

import torch

from .distance import _ceil_positive_fp32
from .scatter import scatter_bool_add_

EPS = 1e-8
MIN_VIEW_Z = _ceil_positive_fp32(EPS)
NO_FACE = 2**31 - 1


def edge(px, py, ax, ay, bx, by):
    return (px - ax) * (by - ay) - (py - ay) * (bx - ax)


def coordinate(side, other, device):
    span = 2 * max(side, other) / other
    offset = span * 0.5
    position = torch.arange(side - 1, -1, -1, dtype=torch.float32, device=device)
    return (position * span + offset) / torch.full_like(position, side) - offset


def depth(px, py, face):
    ax, ay, az = face[:, 0].unbind(-1)
    bx, by, bz = face[:, 1].unbind(-1)
    cx, cy, cz = face[:, 2].unbind(-1)
    minz = torch.minimum(torch.minimum(az, bz), cz)
    face_area = edge(ax, ay, bx, by, cx, cy)
    minx, maxx = face[:, :, 0].amin(1), face[:, :, 0].amax(1)
    miny, maxy = face[:, :, 1].amin(1), face[:, :, 1].amax(1)
    domain = (
        (face_area.abs() > EPS)
        & (minz >= MIN_VIEW_Z)
        & (px >= minx)
        & (px <= maxx)
        & (py >= miny)
        & (py <= maxy)
    )
    area = edge(cx, cy, ax, ay, bx, by) + EPS
    denom = torch.where(domain, area, 1)
    a = edge(px, py, bx, by, cx, cy) / denom
    b = edge(px, py, cx, cy, ax, ay) / denom
    c = edge(px, py, ax, ay, bx, by) / denom
    z = a * az + b * bz + c * cz
    return torch.where(domain & (a > 0) & (b > 0) & (c > 0) & (z >= 0), z, torch.inf)


def pack_views(vertices, faces, rotation, translation):
    """Project six source cameras, carrying view-space z into the rasterizer."""
    world = vertices.unsqueeze(0).expand(rotation.shape[0], -1, -1)
    view = torch.bmm(world, rotation) + translation[:, None, :]
    projected = torch.cat((view[..., :2] * 0.5, view[..., 2:]), dim=-1)
    packed = projected.index_select(1, faces.flatten())
    return view, packed.reshape(len(rotation), len(faces), 3, 3)


def visible_mask(ids, face_count):
    """Fixed-size encoding of the source sorted unique set excluding -1."""
    # IDs are restricted to [-1, face_count - 1]. Promote for scatter after
    # adding the sentinel offset in int32 to avoid int64 arithmetic narrowing.
    keys = (ids.reshape(-1).to(torch.int32) + 1).to(torch.int64)
    seen = torch.zeros(face_count + 1, dtype=torch.bool, device=ids.device)
    scatter_bool_add_(seen, dim=0, index=keys, value=True, reduce="add")
    # Offset-one indexing puts the excluded background at slot 0.
    return seen[1:].clone()


SIDE = 1024
FOOTPRINT = 8
FACE_PAGE = 8192


def bounds(triangles):
    xy = triangles[..., :2]
    # One outward integer rounding at either end covers every FP32 pixel
    # center intersecting the original bbox. The strict fine test is kept.
    low = (xy.amax(1) * (-SIDE / 2) + (SIDE - 1) * 0.5).floor()
    high = (xy.amin(1) * (-SIDE / 2) + (SIDE - 1) * 0.5).ceil()
    return low.clamp(0, SIDE - 1).to(torch.int32), high.clamp(0, SIDE - 1).to(
        torch.int32
    )


def fragments(face, low, high, row_offset, column_offset):
    x = low[:, 0] + column_offset
    y = low[:, 1] + row_offset
    eligible = (x <= high[:, 0]) & (y <= high[:, 1])
    x = x.clamp_max(SIDE - 1)
    y = y.clamp_max(SIDE - 1)
    px = (x.to(torch.float32) * -2 + SIDE - 1) * (1 / SIDE)
    py = (y.to(torch.float32) * -2 + SIDE - 1) * (1 / SIDE)
    z = torch.where(eligible, depth(px, py, face), torch.inf)
    return (y * SIDE + x).reshape(-1), z.reshape(-1)


PLAN_PAGE = 1024
WIDE_CHUNK = 65536
PIXELS = SIDE * SIDE


@dataclass(frozen=True)
class Plan:
    packed: torch.Tensor
    low: torch.Tensor
    high: torch.Tensor
    spans: torch.Tensor
    wide: torch.Tensor
    prefix: torch.Tensor
    metadata: torch.Tensor


@torch.no_grad()
def plan_visibility(packed):
    if (
        packed.dtype != torch.float32
        or packed.ndim != 3
        or packed.shape[1:] != (3, 3)
        or not (0 < len(packed) < NO_FACE)
    ):
        raise ValueError("Expected nonempty FP32 packed [F,3,3]")
    finite = packed.isfinite().flatten(1).all(1)
    safe = torch.where(finite[:, None, None], packed, 0.0)
    low, high = bounds(safe)
    spans = high - low + 1
    wide = (spans > FOOTPRINT).any(1) & finite
    visits = torch.where(wide, spans[:, 0] * spans[:, 1], 0)
    padding = (-len(packed)) % PLAN_PAGE
    visits = torch.cat((visits, visits.new_zeros(padding))).reshape(-1, PLAN_PAGE)
    # Each independent prefix is at most 1024 * 1024**2 == 2**30.
    prefix = torch.cumsum(visits, 1, dtype=torch.int32)
    metadata = torch.cat((prefix[:, -1], (~finite).sum(dtype=torch.int32).reshape(1)))
    return Plan(safe, low, high, spans, wide, prefix, metadata)


def read_schedule(plan):
    """Read only page totals and validation status at the explicit host boundary."""
    return plan.metadata.cpu()


def wide_fragments(plan, page, first, end):
    device = plan.packed.device
    prefix = plan.prefix[page]
    slots = torch.arange(first, end, dtype=torch.int32, device=device)
    local = torch.searchsorted(prefix, slots, right=True, out_int32=True)
    face = local + page * PLAN_PAGE
    offset_base = prefix.index_select(0, (local - 1).clamp_min(0))
    offset_base = torch.where(local > 0, offset_base, 0)
    offset = slots - offset_base
    lo = plan.low.index_select(0, face)
    width = plan.spans[:, 0].index_select(0, face)
    row = torch.div(offset, width, rounding_mode="floor")
    x = lo[:, 0] + offset - row * width
    y = lo[:, 1] + row
    px = (x.to(torch.float32) * -2 + SIDE - 1) * (1 / SIDE)
    py = (y.to(torch.float32) * -2 + SIDE - 1) * (1 / SIDE)
    return (y * SIDE + x), depth(px, py, plan.packed.index_select(0, face)), face


def validate_schedule(plan, metadata):
    if (
        metadata.device.type != "cpu"
        or metadata.dtype != torch.int32
        or metadata.shape != plan.metadata.shape
    ):
        raise ValueError("Expected the packed host page summary")
    counts = metadata.tolist()
    if counts[-1]:
        raise ValueError("Nonfinite packed geometry")
    counts = counts[:-1]
    for page, count in enumerate(counts):
        active_faces = min(PLAN_PAGE, len(plan.packed) - page * PLAN_PAGE)
        if not 0 <= count <= active_faces * PIXELS:
            raise ValueError(
                f"Invalid footprint schedule count at page {page}: {count}"
            )
    return counts


@torch.no_grad()
def raster_with_schedule(plan, metadata):
    counts = validate_schedule(plan, metadata)
    device = plan.packed.device
    best = torch.full((PIXELS,), torch.inf, dtype=torch.float32, device=device)
    smallest = torch.full((PIXELS,), NO_FACE, dtype=torch.int32, device=device)
    largest = torch.full_like(smallest, -1)

    def reduce_depth(pixel, z):
        best.scatter_reduce_(
            0, pixel.to(torch.int64), z, reduce="amin", include_self=True
        )

    def reduce_ids(pixel, z, face):
        hits = (best.index_select(0, pixel) == z) & (z < torch.inf)
        keys = pixel.to(torch.int64)
        smallest.scatter_reduce_(
            0, keys, torch.where(hits, face, NO_FACE), reduce="amin", include_self=True
        )
        largest.scatter_reduce_(
            0, keys, torch.where(hits, face, -1), reduce="amax", include_self=True
        )

    def fast_depth():
        axis = torch.arange(FOOTPRINT, dtype=torch.int32, device=device)
        row = axis[:, None].expand(-1, FOOTPRINT).reshape(-1, 1)
        col = axis.repeat(FOOTPRINT)[:, None]
        cache = []
        for start in range(0, len(plan.packed), FACE_PAGE):
            page = slice(start, start + FACE_PAGE)
            pixel, z = fragments(
                plan.packed[page], plan.low[page], plan.high[page], row, col
            )
            z = torch.where(
                plan.wide[page], torch.inf, z.reshape(FOOTPRINT**2, -1)
            ).reshape(-1)
            reduce_depth(pixel, z)
            cache.append((pixel, z))
        return cache

    cache = fast_depth()

    def wide_pass(reduce):
        for page, count in enumerate(counts):
            for first in range(0, count, WIDE_CHUNK):
                pixel, z, face = wide_fragments(
                    plan, page, first, min(count, first + WIDE_CHUNK)
                )
                reduce(pixel, z, face)

    wide_pass(lambda p, z, _face: reduce_depth(p, z))

    def fast_ids():
        for page, (pixel, z) in enumerate(cache):
            first = page * FACE_PAGE
            width = z.numel() // (FOOTPRINT * FOOTPRINT)
            faces = torch.arange(first, first + width, dtype=torch.int32, device=device)
            reduce_ids(pixel, z, faces.expand(FOOTPRINT**2, -1).reshape(-1))

    fast_ids()
    wide_pass(reduce_ids)

    ids = torch.where(largest >= 0, smallest, -1).reshape(SIDE, SIDE).to(torch.int64)
    return visible_mask(ids, len(plan.packed))
