"""FLEX_GEMM submanifold neighbor-map primitives for Pixal3D."""

import torch
import triton
import triton.language as tl

from .grid import block_grid, row_offset_grid, split_1d


@triton.jit
def _hash32(key, capacity):
    key = key.to(tl.uint32)
    key = (key ^ (key >> 16)) * 0x85EBCA6B
    key = (key ^ (key >> 13)) * 0xC2B2AE35
    return ((key ^ (key >> 16)) % capacity.to(tl.uint32)).to(tl.int32)


@triton.jit
def _coords_to_key(
    batch, x, y, z, WIDTH: tl.constexpr, HEIGHT: tl.constexpr, DEPTH: tl.constexpr
):
    return (((batch.to(tl.uint32) * WIDTH + x) * HEIGHT + y) * DEPTH + z).to(tl.uint32)


@triton.jit
def _insert_coords(
    coords,
    keys,
    indices,
    count,
    capacity,
    W: tl.constexpr,
    H: tl.constexpr,
    D: tl.constexpr,
    GRID_X: tl.constexpr,
):
    idx = tl.program_id(1) * GRID_X + tl.program_id(0)
    if idx < count:
        batch = tl.load(coords + 4 * idx)
        x = tl.load(coords + 4 * idx + 1)
        y = tl.load(coords + 4 * idx + 2)
        z = tl.load(coords + 4 * idx + 3)
        key = _coords_to_key(batch, x, y, z, W, H, D)
        empty = tl.full((), 0xFFFFFFFF, tl.uint32)
        slot = _hash32(key, capacity)
        previous = tl.atomic_cas(keys + slot, empty, key)
        while (previous != empty) & (previous != key):
            slot = (slot + 1) % capacity
            previous = tl.atomic_cas(keys + slot, empty, key)
        tl.store(indices + slot, idx.to(tl.uint32))


@triton.jit
def _lookup_neighbors(
    coords,
    keys,
    indices,
    result,
    capacity,
    count,
    W: tl.constexpr,
    H: tl.constexpr,
    D: tl.constexpr,
    KW: tl.constexpr,
    KH: tl.constexpr,
    KD: tl.constexpr,
    DW: tl.constexpr,
    DH: tl.constexpr,
    DD: tl.constexpr,
    GRID_X: tl.constexpr,
):
    idx = tl.program_id(1) * GRID_X + tl.program_id(0)
    offset = tl.program_id(2)
    volume: tl.constexpr = KW * KH * KD
    empty = tl.full((), 0xFFFFFFFF, tl.uint32)
    if idx < count:
        value = empty
        if offset == volume // 2:
            value = idx.to(tl.uint32)
        else:
            batch = tl.load(coords + 4 * idx)
            x = tl.load(coords + 4 * idx + 1) + (offset // (KH * KD) - KW // 2) * DW
            y = tl.load(coords + 4 * idx + 2) + (offset // KD % KH - KH // 2) * DH
            z = tl.load(coords + 4 * idx + 3) + (offset % KD - KD // 2) * DD
            if (x >= 0) & (x < W) & (y >= 0) & (y < H) & (z >= 0) & (z < D):
                key = _coords_to_key(batch, x, y, z, W, H, D)
                slot = _hash32(key, capacity)
                previous = tl.load(keys + slot)
                while (previous != empty) & (previous != key):
                    slot = (slot + 1) % capacity
                    previous = tl.load(keys + slot)
                if previous == key:
                    value = tl.load(indices + slot)
                    mirror = volume - 1 - offset
                    tl.store(
                        result + value.to(tl.int64) * volume + mirror, idx.to(tl.uint32)
                    )
        tl.store(result + idx.to(tl.int64) * volume + offset, value)


@triton.jit
def _gray_binary_codes(
    neighbor, gray_out, binary_out, count, VOLUME: tl.constexpr, GRID_X: tl.constexpr
):
    idx = tl.program_id(1) * GRID_X + tl.program_id(0)
    if idx < count:
        v = tl.arange(0, 32)
        empty = tl.full((), 0xFFFFFFFF, tl.uint32)
        val = tl.load(neighbor + idx.to(tl.int64) * VOLUME + v, v < VOLUME, empty)
        gray = tl.sum(tl.where(val == empty, 0, 1 << v), axis=0)
        binary = gray
        for shift in tl.static_range(1, VOLUME):
            binary = binary ^ (gray >> shift)
        tl.store(gray_out + idx, gray)
        tl.store(binary_out + idx, binary)


@triton.jit
def _transpose_signal_mask(
    neighbor,
    transposed,
    mask,
    count,
    VOLUME: tl.constexpr,
    BLOCK: tl.constexpr,
    GRID_X: tl.constexpr,
):
    block = tl.program_id(1) * GRID_X + tl.program_id(0)
    element = block * BLOCK + tl.arange(0, BLOCK)
    live = element < count * VOLUME
    offset = element // count
    row = element % count
    empty = tl.full((), 0xFFFFFFFF, tl.uint32)
    value = tl.load(neighbor + row.to(tl.int64) * VOLUME + offset, live, empty)
    tl.store(transposed + element, value, live)
    tl.store(mask + element, value != empty, live)


@triton.jit
def _gather_signal_cache(
    transposed,
    prefix,
    valid_i,
    valid_o,
    segments,
    count,
    VOLUME: tl.constexpr,
    BLOCK: tl.constexpr,
    GRID_X: tl.constexpr,
):
    block = tl.program_id(1) * GRID_X + tl.program_id(0)
    element = block * BLOCK + tl.arange(0, BLOCK)
    empty = tl.full((), 0xFFFFFFFF, tl.uint32)
    value = tl.load(transposed + element, element < count * VOLUME, empty)
    is_valid = value != empty
    rank = tl.load(prefix + element, is_valid, 0) - 1
    tl.store(valid_i + rank, value, is_valid)
    tl.store(valid_o + rank, element % count, is_valid)
    within_segments = (element > 0) & (element <= VOLUME)
    boundaries = tl.load(prefix + element * count - 1, within_segments, 0)
    tl.store(segments + element, boundaries, element <= VOLUME)


@triton.jit
def _segment_mask(
    gray,
    sorted_idx,
    flags,
    counts,
    count,
    BLOCK: tl.constexpr,
    VOLUME: tl.constexpr,
    GRID_X: tl.constexpr,
):
    block = tl.program_id(1) * GRID_X + tl.program_id(0)
    slots = block * BLOCK + tl.arange(0, BLOCK)
    row = tl.load(sorted_idx + slots, slots < count, 0)
    code = tl.load(gray + row, slots < count, 0)
    bit = tl.arange(0, 32)
    is_set = ((code[:, None] >> bit[None, :]) & 1) & (bit[None, :] < VOLUME)
    active = tl.max(is_set, axis=0)
    tl.store(flags + block * VOLUME + bit, active, bit < VOLUME)
    tl.store(counts + block + 1, tl.sum(active, axis=0))


@triton.jit
def _scatter_segment(
    flags, segments, valid, VOLUME: tl.constexpr, GRID_X: tl.constexpr
):
    block = tl.program_id(1) * GRID_X + tl.program_id(0)
    bit = tl.arange(0, 32)
    active = tl.load(flags + block * VOLUME + bit, bit < VOLUME, 0)
    offset = tl.load(segments + block)
    rank = tl.cumsum(active, axis=0) - 1
    tl.store(valid + offset + rank, bit, active != 0)


def build_submanifold_maps(coords, shape, kernel, dilation, hashmap_ratio):
    """Build the 32-bit linear-probing neighbor table and Gray-sort cache on MLU."""
    if coords.ndim != 2 or coords.shape[1] != 4 or coords.dtype != torch.int32:
        raise ValueError(
            "FLEX_GEMM expects flattened int32 [batch, x, y, z] coordinates"
        )
    if coords.device.type != "mlu" or not coords.is_contiguous():
        raise ValueError("FLEX_GEMM expects contiguous MLU coordinates")
    batch, _, width, height, depth = shape
    kw, kh, kd = kernel
    dw, dh, dd = dilation
    count = coords.shape[0]
    capacity = int(hashmap_ratio * count)
    volume = kw * kh * kd
    if batch * width * height * depth >= 0xFFFFFFFF:
        raise ValueError("FLEX_GEMM supports 32-bit spatial keys")
    if not all(size > 0 and size % 2 == 1 for size in kernel) or not 0 < volume < 32:
        raise ValueError(
            "this FLEX_GEMM path requires an odd kernel with fewer than 32 slots"
        )
    if not (0 < count < capacity < 0x7FFFFFFF and min(dilation) > 0):
        raise ValueError(
            "invalid coordinate count, original hash-table capacity or dilation"
        )

    keys = coords.new_full((capacity,), -1).view(torch.uint32)
    indices = coords.new_empty(capacity).view(torch.uint32)
    neighbors = coords.new_full((count, volume), -1).view(torch.uint32)
    row_x, row_y = split_1d(count)
    _insert_coords[(row_x, row_y)](
        coords,
        keys,
        indices,
        count,
        capacity,
        width,
        height,
        depth,
        row_x,
        num_warps=1,
    )
    _lookup_neighbors[row_offset_grid(count, volume // 2 + 1)](
        coords,
        keys,
        indices,
        neighbors,
        capacity,
        count,
        width,
        height,
        depth,
        kw,
        kh,
        kd,
        dw,
        dh,
        dd,
        row_x,
        num_warps=1,
    )
    gray = coords.new_empty(count)
    binary = coords.new_empty(count)
    _gray_binary_codes[(row_x, row_y)](
        neighbors, gray, binary, count, volume, row_x, num_warps=1
    )
    return neighbors, gray, torch.argsort(binary)


def build_signal_cache(neighbors):
    """Keep the original extra cache when ctx.needs_input_grad is true."""
    if (
        neighbors.ndim != 2
        or neighbors.dtype != torch.uint32
        or neighbors.device.type != "mlu"
    ):
        raise ValueError("FLEX_GEMM signal prep expects rank-2 uint32 MLU neighbors")
    count, volume = neighbors.shape
    if not neighbors.is_contiguous() or not (
        0 < count * volume < 0x7FFFFFFF and 0 < volume < 32
    ):
        raise ValueError("invalid contiguous neighbor cache shape")
    mask = torch.empty(count * volume, dtype=torch.int32, device=neighbors.device)
    transposed = mask.new_empty(count * volume).view(torch.uint32)
    threads = 128
    (grid_x, grid_y), blocks = block_grid(count * volume, threads)
    grid = (grid_x, grid_y)
    _transpose_signal_mask[grid](
        neighbors, transposed, mask, count, volume, threads, grid_x, num_warps=1
    )
    prefix = torch.cumsum(mask, dim=0, dtype=torch.int32)
    valid_count = int(prefix[-1].item())
    valid_i = mask.new_empty(valid_count).view(torch.uint32)
    valid_o = mask.new_empty(valid_count).view(torch.uint32)
    segments = mask.new_empty(volume + 1).view(torch.uint32)
    _gather_signal_cache[grid](
        transposed,
        prefix,
        valid_i,
        valid_o,
        segments,
        count,
        volume,
        threads,
        grid_x,
        num_warps=1,
    )
    return valid_i, valid_o, segments


def build_valid_segments(gray, sorted_idx, block_size, volume):
    """Return the original ascending slot order and prefix-summed segment array."""
    if gray.ndim != 1 or gray.dtype != torch.int32 or gray.device.type != "mlu":
        raise ValueError("FLEX_GEMM segment prep expects rank-1 MLU int32 Gray codes")
    if (
        sorted_idx.shape != gray.shape
        or sorted_idx.dtype != torch.int64
        or sorted_idx.device != gray.device
    ):
        raise ValueError(
            "sorted indices must be int64 and match the Gray-code shape and device"
        )
    if (
        block_size < 1
        or block_size & (block_size - 1)
        or not 0 < volume < 32
        or gray.numel() == 0
    ):
        raise ValueError("invalid FLEX_GEMM segment shape")
    steps = triton.cdiv(gray.numel(), block_size)
    step_x, step_y = split_1d(steps)
    flags = gray.new_empty((steps, volume))
    counts = gray.new_zeros(steps + 1)
    _segment_mask[(step_x, step_y)](
        gray,
        sorted_idx,
        flags,
        counts,
        gray.numel(),
        block_size,
        volume,
        step_x,
        num_warps=1,
    )
    segments = torch.cumsum(counts, dim=0, dtype=torch.int32)
    valid = gray.new_empty(int(segments[-1].item()))
    _scatter_segment[(step_x, step_y)](
        flags, segments, valid, volume, step_x, num_warps=1
    )
    return valid, segments
