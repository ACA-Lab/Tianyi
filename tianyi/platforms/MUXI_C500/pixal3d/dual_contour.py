"""Original CuMesh sparse active vertices and ordered FP32 dual contour."""

import torch

from .geometry import intersections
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


def simple_dual_contour(keys, values, coords, udf, width, height, depth):
    if udf.device != coords.device or udf.dtype != torch.float32 or udf.ndim != 1:
        raise ValueError("CuMesh sparse UDF requires FP32 samples on the voxel device")
    corners = _corner_coordinates(coords, x_fastest=True)
    indices = _corner_indices(keys, values, corners, width, height, depth).long()
    if torch.any(indices < 0).item():
        raise ValueError("CuMesh UDF is missing an active voxel corner")
    distances = udf.index_select(0, indices.flatten()).reshape(-1, 8)
    return intersections(coords, distances)
