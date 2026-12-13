"""Submanifold convolution and sparse trilinear sampling on MLU."""

from __future__ import annotations

import torch
from flex_gemm.kernels.triton import indice_weighed_sum_fwd
from flex_gemm.ops import spconv
from flex_gemm.ops.spconv.submanifold_conv3d import (
    SubMConv3dFunction,
    SubMConv3dNeighborCache,
)

from .neighbors import build_signal_cache, build_submanifold_maps, build_valid_segments
from .trilinear import trilinear_neighbor_map


def _compute_neighbor_cache(coords, shape, kernel_size, dilation, needs_grad):
    if coords.device.type != "mlu":
        raise ValueError("FLEX_GEMM neighbor construction requires MLU")
    if (
        not coords.is_contiguous()
        or coords.dtype != torch.int32
        or coords.ndim != 2
        or coords.shape[1] != 4
    ):
        raise ValueError("FLEX_GEMM coords must be contiguous INT32 [N,4]")
    neighbors, gray, sorted_idx = build_submanifold_maps(
        coords,
        shape,
        kernel_size,
        dilation,
        hashmap_ratio=spconv.HASHMAP_RATIO,
    )
    fields = {
        "neighbor_map": neighbors,
        "gray_code": gray,
        "sorted_idx": sorted_idx,
    }
    if needs_grad:
        valid_i, valid_o, valid_seg = build_signal_cache(neighbors)
        fields.update(
            valid_signal_i=valid_i,
            valid_signal_o=valid_o,
            valid_signal_seg=valid_seg,
        )
    return SubMConv3dNeighborCache(**fields)


def _compute_kernel_idx(self, block_size):
    valid, segments = build_valid_segments(
        self["gray_code"],
        self["sorted_idx"],
        block_size,
        int(self["neighbor_map"].shape[1]),
    )
    self[f"valid_kernel_{block_size}"] = valid
    self[f"valid_kernel_seg_{block_size}"] = segments


def install_flex_gemm():
    SubMConv3dFunction._compute_neighbor_cache = staticmethod(_compute_neighbor_cache)
    SubMConv3dNeighborCache.compute_kernel_idx = _compute_kernel_idx


def grid_sample_3d(feats, coords, shape, grid, mode="trilinear"):
    if mode != "trilinear":
        raise NotImplementedError("Pixal3D uses trilinear sampling")
    if (
        feats.device.type != "mlu"
        or coords.device != feats.device
        or grid.device != feats.device
    ):
        raise ValueError("FLEX_GEMM grid sample requires one shared MLU device")
    if feats.dtype != grid.dtype or coords.dtype != torch.int32:
        raise ValueError("FLEX_GEMM grid sample dtype contract mismatch")
    _, channels, width, height, depth = shape[-5:]
    batch, points, _ = grid.shape
    capacity = int(2.0 * coords.shape[0])
    if capacity <= coords.shape[0]:
        raise ValueError("invalid FLEX_GEMM hash table capacity")
    keys = torch.full(
        (capacity,),
        torch.iinfo(torch.uint32).max,
        dtype=torch.uint32,
        device=coords.device,
    )
    values = torch.empty((capacity,), dtype=torch.uint32, device=coords.device)
    neighbors, weight = trilinear_neighbor_map(
        keys, values, coords, grid, int(width), int(height), int(depth)
    )
    out = indice_weighed_sum_fwd(
        feats,
        neighbors.view(-1, 8),
        weight.view(-1, 8),
    ).view(batch, points, int(channels))
    return out
