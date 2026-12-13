"""32-bit Murmur3 voxel adjacency used by the original o-voxel and CuMesh."""

import torch
import triton
import triton.language as tl

from .grid import block_grid, split_1d
from .neighbors import _coords_to_key, _hash32, _insert_coords


@triton.jit
def _lookup_3d(
    keys,
    values,
    coords,
    result,
    capacity,
    count,
    W: tl.constexpr,
    H: tl.constexpr,
    D: tl.constexpr,
    BLOCK: tl.constexpr,
    GRID_X: tl.constexpr,
):
    block = tl.program_id(1) * GRID_X + tl.program_id(0)
    row = block * BLOCK + tl.arange(0, BLOCK)
    live = row < count
    address = coords + row.to(tl.int64) * 4
    batch = tl.load(address, live, 0)
    x = tl.load(address + 1, live, 0)
    y = tl.load(address + 2, live, 0)
    z = tl.load(address + 3, live, 0)
    valid = live & (x >= 0) & (x < W) & (y >= 0) & (y < H) & (z >= 0) & (z < D)
    key = _coords_to_key(batch, x, y, z, W, H, D)
    empty = tl.full((BLOCK,), 0xFFFFFFFF, tl.uint32)
    slot = _hash32(key, capacity)
    current = tl.load(keys + slot, valid, empty)
    pending = valid & (current != empty) & (current != key)
    while tl.sum(pending.to(tl.int32), axis=0) != 0:
        slot = tl.where(pending, (slot + 1) % capacity, slot)
        current = tl.where(pending, tl.load(keys + slot, pending, empty), current)
        pending = valid & (current != empty) & (current != key)
    found = valid & (current != empty) & (current == key)
    value = tl.load(values + slot, found, empty)
    tl.store(result + row, value, live)


def check_table(keys, values, coords, width, height, depth):
    if not (
        keys.device == values.device == coords.device and coords.device.type == "mlu"
    ):
        raise ValueError("voxel hash requires inputs on the same MLU device")
    if (
        keys.dtype != torch.uint32
        or values.dtype != torch.uint32
        or coords.dtype != torch.int32
        or keys.ndim != 1
        or values.shape != keys.shape
        or coords.ndim != 2
        or coords.shape[1] != 4
        or not all(t.is_contiguous() for t in (keys, values, coords))
    ):
        raise ValueError(
            "expected contiguous uint32 tables and int32 [batch, x, y, z] coordinates"
        )
    if (
        not 0 < keys.numel() < 0x7FFFFFFF
        or coords.shape[0] >= 0x7FFFFFFF
        or min(width, height, depth) <= 0
        or width * height * depth >= 2**32
    ):
        raise ValueError("voxel lookup requires a 32-bit spatial hash")


def insert_3d_idx_as_val(keys, values, coords, width, height, depth):
    check_table(keys, values, coords, width, height, depth)
    count = coords.shape[0]
    if not 0 < count < keys.numel():
        raise ValueError(
            "original voxel occupancy must fit strictly within the hash capacity"
        )
    row_x, row_y = split_1d(count)
    _insert_coords[(row_x, row_y)](
        coords,
        keys,
        values,
        count,
        keys.numel(),
        width,
        height,
        depth,
        row_x,
        num_warps=1,
    )


def lookup_3d(keys, values, coords, width, height, depth):
    check_table(keys, values, coords, width, height, depth)
    count = coords.shape[0]
    result = torch.empty(count, dtype=torch.uint32, device=coords.device)
    if count:
        block = 128
        (grid_x, grid_y), _ = block_grid(count, block)
        _lookup_3d[(grid_x, grid_y)](
            keys,
            values,
            coords,
            result,
            keys.numel(),
            count,
            width,
            height,
            depth,
            block,
            grid_x,
            num_warps=1,
        )
    return result
