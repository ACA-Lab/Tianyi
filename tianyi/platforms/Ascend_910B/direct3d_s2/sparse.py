"""Direct3D-S2 convolutions and mean pooling on occupied voxels."""

import math
from itertools import product

import numpy as np
import torch
from torch import nn


def make_ntuple(value, ndim):
    return tuple(value) if isinstance(value, (tuple, list)) else (value,) * ndim


class SparseGrid:
    def __init__(self, feats, coords, stride=1, spatial_range=None):
        self.F, self.C = feats, coords
        self.stride = make_ntuple(stride, 3)
        self.spatial_range = spatial_range

    @property
    def coords(self):
        return self.C


def _neighbors(coords):
    # Pad the grid so border cells use the same 27 offsets as interior cells.
    cells = coords.cpu().numpy()
    if np.any(cells[:, 0] != 0) or np.any(cells[:, 1:] < 0):
        raise ValueError("Expected nonnegative voxel coordinates for one object")
    xyz = cells[:, 1:] + 1
    lookup = np.full(xyz.max(axis=0) + 2, -1, dtype=np.int32)
    z, y, x = xyz.T
    lookup[z, y, x] = np.arange(len(xyz), dtype=np.int32)
    if not np.array_equal(lookup[z, y, x], np.arange(len(xyz))):
        raise ValueError("Duplicate Direct3D-S2 voxel coordinates")
    for index, (dz, dy, dx) in enumerate(product(range(-1, 2), repeat=3)):
        src = lookup[z + dz, y + dy, x + dx]
        dest = np.flatnonzero(src >= 0)
        if len(dest):
            rows = torch.from_numpy(src[dest].astype(np.int64)).to(coords.device)
            yield index, rows, torch.from_numpy(dest).to(coords.device)


def conv3d(input, weight, kernel_size, stride, dilation, padding, bias, training):
    if make_ntuple(stride, 3) != (1, 1, 1) or make_ntuple(dilation, 3) != (1, 1, 1):
        raise ValueError("Direct3D-S2 uses unit stride and dilation")
    feats = input.F
    if kernel_size == (1, 1, 1):
        result = feats @ weight.reshape(feats.shape[1], -1)
    elif kernel_size == (3, 3, 3):
        result = feats.new_zeros(len(feats), weight.shape[2], dtype=torch.float32)
        for index, rows, targets in _neighbors(input.C):
            kernel = weight[index].float()
            for src, dest in zip(rows.split(131072), targets.split(131072)):
                contribution = feats.index_select(0, src).float() @ kernel
                result.index_copy_(0, dest, result.index_select(0, dest) + contribution)
        result = result.to(feats.dtype)
    else:
        raise ValueError(f"Unsupported Direct3D-S2 kernel {kernel_size}")
    if bias is not None:
        result = result + bias
    return SparseGrid(result, input.C, input.stride, input.spatial_range)


class Conv3d(nn.Module):
    def __init__(
        self, in_channels, out_channels, kernel_size, stride, padding, dilation, bias
    ):
        super().__init__()
        self.out_channels = out_channels
        self.kernel_size = make_ntuple(kernel_size, 3)
        self.stride = make_ntuple(stride, 3)
        self.padding = padding
        self.dilation = dilation
        volume = math.prod(self.kernel_size)
        shape = (in_channels, out_channels)
        if volume != 1:
            shape = (volume, *shape)
        self.kernel = nn.Parameter(torch.empty(shape))
        self.bias = nn.Parameter(torch.empty(out_channels)) if bias else None
        bound = 1 / math.sqrt(volume * in_channels)
        for parameter in self.parameters():
            nn.init.uniform_(parameter, -bound, bound)

    def forward(self, input):
        return conv3d(
            input,
            self.kernel,
            self.kernel_size,
            self.stride,
            self.dilation,
            self.padding,
            self.bias,
            self.training,
        )


def _limbs(values):
    # Each FP16 value is an integer multiple of 2^-24. Radix 2^14 keeps
    # sums of up to 512 terms in each limb exactly representable in FP32.
    high = (values / 16).round()
    rest = (values - high * 16) * 1024
    middle = rest.round()
    return high, middle, (rest - middle) * 16384


def _mean_half(feats, indices, counts):
    def scatter(values):
        sums = values.new_zeros(len(counts), values.shape[1])
        return sums.index_add_(0, indices, values)

    high, middle, low = map(scatter, _limbs(feats.float()))
    # scatter_reduce includes a zero from the original destination.
    divisor = counts[:, None].float() + 1
    total = (high * 16384 + middle) * 16384 + low
    center = (total * 2.0**-24 / divisor).half().float()
    # Compare the exact sum against the two adjacent FP16 midpoints.
    delta = (center.abs() * 0.0006).clamp_min(2.0**-24)
    result = center
    for sign in (-1, 1):
        neighbor = (center + sign * delta).half().float()
        midpoint = (neighbor + center) * 0.5
        mid_high, mid_middle, mid_low = _limbs(midpoint * divisor)
        diff = (
            ((high - mid_high) * 16384 + (middle - mid_middle)) * 16384
            + (low - mid_low)
        ) * sign
        result = torch.where(
            diff > 0, neighbor, torch.where(diff == 0, midpoint, result)
        )
    return result.half()


def downsample(feats, coords, factor):
    if tuple(factor) != (8, 8, 8) or feats.dtype != torch.float16:
        raise ValueError("Direct3D-S2 pooling expects FP16 features in 8³ blocks")
    cells = coords.cpu().numpy().copy()
    cells[:, 1:] //= 8
    unique, indices, counts = np.unique(
        cells, axis=0, return_inverse=True, return_counts=True
    )
    inverse = torch.from_numpy(indices).to(feats.device)
    pooled = _mean_half(feats, inverse, torch.from_numpy(counts).to(feats.device))
    return pooled, torch.from_numpy(unique).to(feats.device), inverse
