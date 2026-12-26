"""Traverse voxels and interpolate SceneDreamer's five-dimensional hash grid on MLU590."""

import math

import numpy as np
import torch
import triton
import triton.language as tl


@triton.jit
def _ray_kernel(
    voxels,
    camera,
    indices,
    depth,
    rays,
    PIXELS: tl.constexpr,
    WIDTH: tl.constexpr,
    SIZE_X: tl.constexpr,
    SIZE_Y: tl.constexpr,
    SIZE_Z: tl.constexpr,
    STRIDE_X: tl.constexpr,
    STRIDE_Y: tl.constexpr,
    STRIDE_Z: tl.constexpr,
    MAX_HITS: tl.constexpr,
    FOCAL: tl.constexpr,
    CENTER_Y: tl.constexpr,
    CENTER_X: tl.constexpr,
    BLOCK: tl.constexpr,
):
    pixel = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    valid = pixel < PIXELS
    row = pixel // WIDTH
    col = pixel % WIDTH
    o0 = tl.load(camera)
    o1 = tl.load(camera + 1)
    o2 = tl.load(camera + 2)
    a = CENTER_Y - row.to(tl.float32)
    b = col.to(tl.float32) - CENTER_X
    r0 = tl.load(camera + 9) * a + tl.load(camera + 6) * b + tl.load(camera + 3) * FOCAL
    r1 = (
        tl.load(camera + 10) * a + tl.load(camera + 7) * b + tl.load(camera + 4) * FOCAL
    )
    r2 = (
        tl.load(camera + 11) * a + tl.load(camera + 8) * b + tl.load(camera + 5) * FOCAL
    )
    length = tl.sqrt(r0 * r0 + r1 * r1 + r2 * r2)
    d0 = r0 / length
    d1 = r1 / length
    d2 = r2 / length
    tl.store(rays + pixel * 3, d0, valid)
    tl.store(rays + pixel * 3 + 1, d1, valid)
    tl.store(rays + pixel * 3 + 2, d2, valid)
    for j in tl.static_range(MAX_HITS):
        tl.store(indices + pixel * MAX_HITS + j, 0, valid)
        tl.store(depth + pixel * MAX_HITS + j, float("nan"), valid)
        tl.store(depth + PIXELS * MAX_HITS + pixel * MAX_HITS + j, float("nan"), valid)
    c0 = tl.full((BLOCK,), tl.floor(o0).to(tl.int32), tl.int32)
    c1 = tl.full((BLOCK,), tl.floor(o1).to(tl.int32), tl.int32)
    c2 = tl.full((BLOCK,), tl.floor(o2).to(tl.int32), tl.int32)
    t0 = tl.where(
        d0 > 0, (c0 + 1 - o0) / d0, tl.where(d0 < 0, (c0 - o0) / d0, float("inf"))
    )
    t1 = tl.where(
        d1 > 0, (c1 + 1 - o1) / d1, tl.where(d1 < 0, (c1 - o1) / d1, float("inf"))
    )
    t2 = tl.where(
        d2 > 0, (c2 + 1 - o2) / d2, tl.where(d2 < 0, (c2 - o2) / d2, float("inf"))
    )
    hits = tl.zeros((BLOCK,), tl.int32)
    active = valid
    # Break equal-distance ties in x, y, z order, as in the CUDA traversal.
    while tl.sum(active.to(tl.int32), 0) > 0:
        step_x = (t0 <= t1) & (t0 <= t2) & active
        step_y = (~step_x) & (t1 <= t2) & active
        step_z = (~step_x) & (~step_y) & active
        enter = tl.where(step_x, t0, tl.where(step_y, t1, t2))
        c0 += tl.where(step_x, tl.where(d0 > 0, 1, -1), 0)
        c1 += tl.where(step_y, tl.where(d1 > 0, 1, -1), 0)
        c2 += tl.where(step_z, tl.where(d2 > 0, 1, -1), 0)
        outside_x = step_x & tl.where(d0 > 0, c0 >= SIZE_X, c0 < 0)
        outside_y = step_y & tl.where(d1 > 0, c1 >= SIZE_Y, c1 < 0)
        outside_z = step_z & tl.where(d2 > 0, c2 >= SIZE_Z, c2 < 0)
        t0 = tl.where(step_x, tl.where(d0 > 0, (c0 + 1 - o0) / d0, (c0 - o0) / d0), t0)
        t1 = tl.where(step_y, tl.where(d1 > 0, (c1 + 1 - o1) / d1, (c1 - o1) / d1), t1)
        t2 = tl.where(step_z, tl.where(d2 > 0, (c2 + 1 - o2) / d2, (c2 - o2) / d2), t2)
        active = active & ~(outside_x | outside_y | outside_z)
        inside = (
            (c0 >= 0)
            & (c0 < SIZE_X)
            & (c1 >= 0)
            & (c1 < SIZE_Y)
            & (c2 >= 0)
            & (c2 < SIZE_Z)
        )
        voxel_id = tl.load(
            voxels + c0 * STRIDE_X + c1 * STRIDE_Y + c2 * STRIDE_Z,
            mask=active & inside,
            other=0,
        )
        hit = active & inside & (voxel_id != 0)
        leave = tl.minimum(t0, tl.minimum(t1, t2))
        tl.store(indices + pixel * MAX_HITS + hits, voxel_id, hit)
        tl.store(depth + pixel * MAX_HITS + hits, enter, hit)
        tl.store(depth + PIXELS * MAX_HITS + pixel * MAX_HITS + hits, leave, hit)
        hits += hit.to(tl.int32)
        active = active & (hits < MAX_HITS)


@triton.jit
def _hash_kernel(
    points,
    embeddings,
    offsets,
    output,
    POINTS: tl.constexpr,
    LEVELS: tl.constexpr,
    CHANNELS: tl.constexpr,
    LOG_SCALE: tl.constexpr,
    RESOLUTION: tl.constexpr,
    BLOCK: tl.constexpr,
):
    i = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    level = tl.program_id(1)
    channel = tl.arange(0, CHANNELS)
    x0 = tl.load(points + i * 5, mask=i < POINTS, other=0)
    x1 = tl.load(points + i * 5 + 1, mask=i < POINTS, other=0)
    x2 = tl.load(points + i * 5 + 2, mask=i < POINTS, other=0)
    x3 = tl.load(points + i * 5 + 3, mask=i < POINTS, other=0)
    x4 = tl.load(points + i * 5 + 4, mask=i < POINTS, other=0)
    inside = ~(
        (x0 < 0)
        | (x0 > 1)
        | (x1 < 0)
        | (x1 > 1)
        | (x2 < 0)
        | (x2 > 1)
        | (x3 < 0)
        | (x3 > 1)
        | (x4 < 0)
        | (x4 > 1)
    )
    scale = tl.exp2(level * LOG_SCALE) * RESOLUTION - 1.0
    p0 = x0 * scale + 0.5
    p1 = x1 * scale + 0.5
    p2 = x2 * scale + 0.5
    p3 = x3 * scale + 0.5
    p4 = x4 * scale + 0.5
    q0 = tl.floor(p0)
    q1 = tl.floor(p1)
    q2 = tl.floor(p2)
    q3 = tl.floor(p3)
    q4 = tl.floor(p4)
    f0 = p0 - q0
    f1 = p1 - q1
    f2 = p2 - q2
    f3 = p3 - q3
    f4 = p4 - q4
    b0 = q0.to(tl.uint32)
    b1 = q1.to(tl.uint32)
    b2 = q2.to(tl.uint32)
    b3 = q3.to(tl.uint32)
    b4 = q4.to(tl.uint32)
    start = tl.load(offsets + level)
    table_size = tl.load(offsets + level + 1) - start
    result = tl.zeros((BLOCK, CHANNELS), tl.float32)
    # Each of the five coordinates contributes a lower and an upper grid point.
    for corner in tl.static_range(32):
        h0 = b0 + (corner & 1)
        h1 = b1 + ((corner >> 1) & 1)
        h2 = b2 + ((corner >> 2) & 1)
        h3 = b3 + ((corner >> 3) & 1)
        h4 = b4 + ((corner >> 4) & 1)
        hashed = (
            h0
            ^ (h1 * 2654435761).to(tl.uint32)
            ^ (h2 * 805459861).to(tl.uint32)
            ^ (h3 * 3674653429).to(tl.uint32)
            ^ (h4 * 2097192037).to(tl.uint32)
        )
        index = hashed % table_size.to(tl.uint32)
        weight = (
            tl.where((corner & 1) != 0, f0, 1.0 - f0)
            * tl.where((corner & 2) != 0, f1, 1.0 - f1)
            * tl.where((corner & 4) != 0, f2, 1.0 - f2)
            * tl.where((corner & 8) != 0, f3, 1.0 - f3)
            * tl.where((corner & 16) != 0, f4, 1.0 - f4)
        )
        value = tl.load(
            embeddings + (start + index[:, None]) * CHANNELS + channel[None, :],
            mask=(i < POINTS)[:, None],
            other=0,
        )
        result += weight[:, None] * value
    tl.store(
        output + i[:, None] * (LEVELS * CHANNELS) + level * CHANNELS + channel[None, :],
        tl.where(inside[:, None], result, 0.0),
        mask=(i < POINTS)[:, None],
    )


def ray_voxel_intersection_perspective(
    voxel, ori, direction, up, f, c, img_dims, max_samples
):
    # Build the camera basis in host FP32, matching the original C++ launcher.
    ori = ori.detach().cpu().numpy().astype(np.float32)
    forward = direction.detach().cpu().numpy().astype(np.float32)
    u = up.detach().cpu().numpy().astype(np.float32)

    def normal(x):
        return x / np.sqrt(np.sum(x * x, dtype=np.float32), dtype=np.float32)

    forward = normal(forward)
    side = normal(np.cross(forward, u))
    u = normal(np.cross(side, forward))
    camera = torch.from_numpy(np.concatenate([ori, forward, side, u])).to(voxel.device)
    height, width = map(int, img_dims)
    ids = torch.empty(
        (height, width, max_samples, 1), dtype=torch.int32, device=voxel.device
    )
    depth = torch.empty(
        (2, height, width, max_samples, 1), dtype=torch.float32, device=voxel.device
    )
    rays = torch.empty((height, width, 1, 3), dtype=torch.float32, device=voxel.device)
    _ray_kernel[(triton.cdiv(height * width, 128),)](
        voxel,
        camera,
        ids,
        depth,
        rays,
        height * width,
        width,
        *voxel.shape,
        *voxel.stride(),
        int(max_samples),
        float(f),
        float(c[0]),
        float(c[1]),
        128,
    )
    return ids, depth, rays


def grid_encode(
    inputs,
    embeddings,
    offsets,
    per_level_scale,
    base_resolution,
    calc_grad_inputs=False,
    gridtype=0,
    align_corners=False,
):
    if (
        inputs.shape[-1] != 5
        or embeddings.dtype != torch.float32
        or gridtype != 0
        or align_corners
        or calc_grad_inputs
    ):
        raise ValueError("Expected a five-dimensional FP32 hash grid for inference")
    count = inputs.shape[0]
    levels = offsets.numel() - 1
    channels = embeddings.shape[1]
    if (
        channels not in (1, 2, 4, 8)
        or base_resolution < 16
        or embeddings.shape[0] // levels > (base_resolution + 1) ** 5
    ):
        raise ValueError("This kernel requires a hashed table at every resolution")
    out = torch.empty(
        (count, levels * channels), device=inputs.device, dtype=embeddings.dtype
    )
    _hash_kernel[(triton.cdiv(count, 128), levels)](
        inputs.contiguous(),
        embeddings.contiguous(),
        offsets,
        out,
        count,
        levels,
        channels,
        float(np.float32(np.log2(per_level_scale))),
        int(base_resolution),
        128,
    )
    return out


def positional_encoding(x, pe_degrees, dim=-1, incl_orig=False):
    dim = dim % x.ndim
    parts = []
    for degree in range(pe_degrees):
        angle = x * (math.pi * (2**degree))
        parts.extend([torch.sin(angle), torch.cos(angle)])
    if incl_orig:
        parts.append(x)
    # Append the raw coordinates after all sine and cosine blocks.
    return torch.cat(parts, dim=dim) if parts else x.narrow(dim, 0, 0)
