"""SparseNeuS convolutions on a single 3D lattice."""

import itertools

import numpy as np
import torch
from torch import nn

# TorchSparse stores the x offset in the fastest changing dimension.
OFFSETS = np.array([(x, y, z) for z, y, x in itertools.product((-1, 0, 1), repeat=3)])


class SparseTensor:
    def __init__(self, features, coords, stride=1, previous=None):
        if torch.is_tensor(coords):
            coords = coords.cpu().numpy().astype(np.int64)
            if coords.shape[1] != 4 or coords[:, 3].any():
                raise ValueError(
                    "Expected one volume with (x, y, z, batch) coordinates"
                )
            coords = coords[:, :3]
        self.F = features
        self.xyz = coords
        self.stride = stride
        self.previous = previous

    def replace(self, features):
        return SparseTensor(features, self.xyz, self.stride, self.previous)

    def __add__(self, other):
        if self.xyz is not other.xyz or self.stride != other.stride:
            raise ValueError("Sparse residuals must share the same lattice")
        return self.replace(self.F + other.F)


def downsample(points):
    """Keep even sites within one voxel of any occupied site."""
    occupied = np.zeros(tuple(points.max(axis=0) + 2), bool)
    occupied[tuple(points.T)] = True
    for axis in range(3):
        mask = occupied.swapaxes(0, axis)
        old = mask.copy()
        mask[1:] |= old[:-1]
        mask[:-1] |= old[1:]
    sites = 2 * np.argwhere(occupied[::2, ::2, ::2])
    return sites[(sites >= points.min(axis=0)).all(axis=1)]


def pairs(coords, spacing, stride):
    points = coords // spacing
    sites = downsample(points) if stride == 2 else points
    # Padding keeps all 27 lookups in bounds, even for the last strided site.
    index = np.full(tuple(points.max(axis=0) + 4), -1, np.int32)
    index[tuple(points.T + 1)] = np.arange(len(points))
    edges = []
    for offset in OFFSETS:
        src = index[tuple((sites + offset + 1).T)]
        dst = np.flatnonzero(src >= 0)
        edges.append(
            (torch.from_numpy(src[dst].astype(np.int64)), torch.from_numpy(dst))
        )
    return (coords if stride == 1 else sites * spacing), edges


class Conv3d(nn.Module):
    def __init__(
        self, inc, outc, kernel_size=3, stride=1, dilation=1, transposed=False
    ):
        super().__init__()
        if (kernel_size, dilation) != (3, 1) or stride not in (1, 2):
            raise ValueError("SparseNeuS requires 3x3x3 kernels with stride 1 or 2")
        self.kernel = nn.Parameter(torch.empty(27, inc, outc))
        nn.init.uniform_(self.kernel, -0.1, 0.1)
        self.stride = stride
        self.transposed = transposed

    def forward(self, x):
        if self.transposed:
            xyz, edges, previous = x.previous
            spacing = x.stride // self.stride
        else:
            xyz, edges = pairs(x.xyz, x.stride, self.stride)
            previous = (x.xyz, edges, x.previous) if self.stride == 2 else x.previous
            spacing = x.stride * self.stride
        output = x.F.new_zeros((len(xyz), self.kernel.shape[-1]))
        for weight, (src, dst) in zip(self.kernel.unbind(), edges):
            if self.transposed:
                src, dst = dst, src
            if not len(src):
                continue
            src, dst = src.to(x.F.device), dst.to(x.F.device)
            features = x.F.index_select(0, src) @ weight
            # Each offset maps to distinct destinations. Accumulate in kernel order.
            output.index_copy_(0, dst, output.index_select(0, dst) + features)
        return SparseTensor(output, xyz, spacing, previous)


class BatchNorm(nn.BatchNorm1d):
    def forward(self, x):
        return x.replace(super().forward(x.F))


class ReLU(nn.ReLU):
    def forward(self, x):
        return x.replace(super().forward(x.F))
