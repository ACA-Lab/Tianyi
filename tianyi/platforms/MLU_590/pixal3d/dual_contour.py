"""Original CuMesh sparse active vertices and ordered FP32 dual contour."""

import torch
import triton
import triton.language as tl

from .voxel_hash import lookup_3d


def _corner_coordinates(coords, x_fastest):
    if x_fastest:
        offsets = [(x, y, z) for z in range(2) for y in range(2) for x in range(2)]
    else:
        offsets = [(x, y, z) for x in range(2) for y in range(2) for z in range(2)]
    return coords[:, None, :] + torch.tensor(
        offsets, device=coords.device, dtype=torch.int32
    )


def _corner_indices(keys, values, corners, width, height, depth):
    flat = corners.reshape(-1, 3)
    query = torch.cat((torch.zeros_like(flat[:, :1]), flat), dim=-1).contiguous()
    return (
        lookup_3d(keys, values, query, width, height, depth)
        .view(torch.int32)
        .reshape(-1, 8)
    )


def get_sparse_voxel_grid_active_vertices(keys, values, coords, width, height, depth):
    # The original two-pass count/offset kernel emits voxel corners in this order,
    # preserving repeated missing corners for the later vertex hash insertion.
    corners = _corner_coordinates(coords, x_fastest=False)
    indices = _corner_indices(keys, values, corners, width, height, depth)
    missing = indices == -1
    missing[:, 0] = True
    return corners[missing]


@triton.jit
def _intersections(coords, corners, vertices, directions, count, BLOCK: tl.constexpr):
    idx = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    live = idx < count
    idx = idx.to(tl.int64)
    px = tl.load(coords + idx * 3, live, 0)
    py = tl.load(coords + idx * 3 + 1, live, 0)
    pz = tl.load(coords + idx * 3 + 2, live, 0)
    sx = tl.zeros((BLOCK,), tl.float32)
    sy = tl.zeros((BLOCK,), tl.float32)
    sz = tl.zeros((BLOCK,), tl.float32)
    total = tl.zeros((BLOCK,), tl.int32)
    for axis in tl.static_range(3):
        for u in tl.static_range(2):
            for v in tl.static_range(2):
                x = 0 if axis == 0 else u
                y = 0 if axis == 1 else (u if axis == 0 else v)
                z = 0 if axis == 2 else v
                first = x + 2 * y + 4 * z
                second = first + (1 << axis)
                left = tl.load(corners + idx * 8 + first, live, 0.0)
                right = tl.load(corners + idx * 8 + second, live, 0.0)
                forward = (left < 0.0) & (right >= 0.0)
                reverse = (left >= 0.0) & (right < 0.0)
                crosses = forward | reverse
                shift = -left / tl.where(crosses, right - left, 1.0)
                ix = (px + x).to(tl.float32) + (shift if axis == 0 else 0.0)
                iy = (py + y).to(tl.float32) + (shift if axis == 1 else 0.0)
                iz = (pz + z).to(tl.float32) + (shift if axis == 2 else 0.0)
                sx += tl.where(crosses, ix, 0.0)
                sy += tl.where(crosses, iy, 0.0)
                sz += tl.where(crosses, iz, 0.0)
                total += crosses.to(tl.int32)
                if u == 1 and v == 1:
                    tl.store(
                        directions + idx * 3 + axis,
                        forward.to(tl.int32) - reverse.to(tl.int32),
                        live,
                    )
    denom = tl.maximum(total, 1).to(tl.float32)
    tl.store(
        vertices + idx * 3,
        tl.where(total != 0, sx / denom, px.to(tl.float32) + 0.5),
        live,
    )
    tl.store(
        vertices + idx * 3 + 1,
        tl.where(total != 0, sy / denom, py.to(tl.float32) + 0.5),
        live,
    )
    tl.store(
        vertices + idx * 3 + 2,
        tl.where(total != 0, sz / denom, pz.to(tl.float32) + 0.5),
        live,
    )


def simple_dual_contour(keys, values, coords, udf, width, height, depth):
    if udf.device != coords.device or udf.dtype != torch.float32 or udf.ndim != 1:
        raise ValueError("CuMesh sparse UDF requires FP32 samples on the voxel device")
    corners = _corner_coordinates(coords, x_fastest=True)
    indices = _corner_indices(keys, values, corners, width, height, depth).long()
    if torch.any(indices < 0).item():
        raise ValueError("CuMesh UDF is missing an active voxel corner")
    distances = udf.index_select(0, indices.flatten()).reshape(-1, 8)
    verts = udf.new_empty(coords.shape)
    directions = coords.new_empty(coords.shape)
    if coords.shape[0]:
        _intersections[(triton.cdiv(coords.shape[0], 128),)](
            coords.contiguous(),
            distances,
            verts,
            directions,
            coords.shape[0],
            128,
            enable_fp_fusion=False,
        )
    return verts, directions
