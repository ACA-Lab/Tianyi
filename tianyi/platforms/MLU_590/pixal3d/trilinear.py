"""Port the active FLEX_GEMM trilinear neighbor map to MLU."""

import torch
import triton
import triton.language as tl

from .grid import block_grid, split_1d
from .neighbors import _coords_to_key, _hash32, _insert_coords


@triton.jit
def _trilinear_neighbors(
    keys,
    values,
    query,
    neighbors,
    weights,
    capacity,
    points,
    query_len,
    W: tl.constexpr,
    H: tl.constexpr,
    D: tl.constexpr,
    BLOCK: tl.constexpr,
    GRID_X: tl.constexpr,
):
    block = tl.program_id(1) * GRID_X + tl.program_id(0)
    point = block * BLOCK + tl.arange(0, BLOCK)
    live = point < points
    point_offset = point.to(tl.int64)
    batch = point // query_len
    qx = tl.load(query + 3 * point_offset, live, 0.0)
    qy = tl.load(query + 3 * point_offset + 1, live, 0.0)
    qz = tl.load(query + 3 * point_offset + 2, live, 0.0)
    bx = tl.floor(qx - 0.5).to(tl.int32)
    by = tl.floor(qy - 0.5).to(tl.int32)
    bz = tl.floor(qz - 0.5).to(tl.int32)
    total = tl.zeros((BLOCK,), tl.float32)
    empty = tl.full((BLOCK,), 0xFFFFFFFF, tl.uint32)

    for corner in tl.static_range(8):
        x = bx + (corner & 1)
        y = by + ((corner >> 1) & 1)
        z = bz + ((corner >> 2) & 1)
        valid = live & (x >= 0) & (x < W) & (y >= 0) & (y < H) & (z >= 0) & (z < D)
        key = _coords_to_key(batch, x, y, z, W, H, D)
        slot = _hash32(key, capacity)
        current = tl.load(keys + slot, valid, empty)
        pending = valid & (current != empty) & (current != key)
        while tl.sum(pending.to(tl.int32), axis=0) != 0:
            slot = tl.where(pending, (slot + 1) % capacity, slot)
            current = tl.where(pending, tl.load(keys + slot, pending, empty), current)
            pending = valid & (current != empty) & (current != key)

        found = valid & (current == key)
        # C++ aggregate initialization leaves only slot zero at UINT32_MAX.
        missing = 0xFFFFFFFF if corner == 0 else 0
        value = tl.load(values + slot, found, missing)
        xy = (1.0 - tl.abs(qx - x - 0.5)) * (1.0 - tl.abs(qy - y - 0.5))
        dz = 1.0 - tl.abs(qz - z - 0.5)
        weight = tl.where(found, xy * dz, 0.0)
        total = tl.where(found, tl.fma(xy, dz, total), total)
        tl.store(neighbors + point_offset * 8 + corner, value, live)
        tl.store(weights + point_offset * 8 + corner, weight, live)

    denominator = tl.maximum(total, 1e-12)
    for corner in tl.static_range(8):
        entry = weights + point_offset * 8 + corner
        weight = tl.load(entry, live, 0.0)
        tl.store(entry, weight / denominator, live)


def trilinear_neighbor_map(keys, values, coords, query, width, height, depth):
    """Match the CUDA helper's output layout for the original weighted-sum kernel."""
    if (
        not (keys.device == values.device == coords.device == query.device)
        or coords.device.type != "mlu"
    ):
        raise ValueError("FLEX_GEMM trilinear lookup requires one shared MLU device")
    if (
        keys.ndim != 1
        or values.shape != keys.shape
        or keys.dtype != torch.uint32
        or values.dtype != torch.uint32
        or coords.dtype != torch.int32
        or query.dtype != torch.float32
    ):
        raise ValueError("invalid FLEX_GEMM key, value, coordinate or query dtype")
    if (
        coords.ndim != 2
        or coords.shape[1] != 4
        or query.ndim != 3
        or query.shape[2] != 3
        or not all(t.is_contiguous() for t in (keys, values, coords, query))
    ):
        raise ValueError("invalid FLEX_GEMM trilinear lookup shapes or strides")
    batch, query_len, _ = query.shape
    count = coords.shape[0]
    capacity = keys.numel()
    points = batch * query_len
    if (
        not (0 < count < capacity < 0x7FFFFFFF and 0 < points < 0x7FFFFFFF)
        or min(width, height, depth) <= 0
        or batch * width * height * depth >= 0xFFFFFFFF
    ):
        raise ValueError(
            "Pixal3D trilinear lookup expects a nonempty 32-bit hash table and grid"
        )
    shape = (batch, query_len, 8)
    neighbors = torch.empty(shape, dtype=torch.uint32, device=query.device)
    weights = torch.empty(shape, dtype=torch.float32, device=query.device)
    row_x, row_y = split_1d(count)
    _insert_coords[(row_x, row_y)](
        coords,
        keys,
        values,
        count,
        capacity,
        width,
        height,
        depth,
        row_x,
        num_warps=1,
    )
    block = 64
    (grid_x, grid_y), _ = block_grid(points, block)
    _trilinear_neighbors[(grid_x, grid_y)](
        keys,
        values,
        query,
        neighbors,
        weights,
        capacity,
        points,
        query_len,
        width,
        height,
        depth,
        block,
        grid_x,
        enable_fp_fusion=False,
        num_warps=1,
    )
    return neighbors, weights
