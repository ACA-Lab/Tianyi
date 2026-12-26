"""ShapeR's legacy sparse convolutions with PyTorch gather and index_add."""

import itertools
import math

import torch
from torch import nn


def triple(value):
    return (value,) * 3 if isinstance(value, int) else tuple(value)


class SparseTensor:
    def __init__(self, feats, coords, stride=1):
        self.feats = feats
        self.coords = coords
        self.stride = triple(stride)
        self.maps = {}

    @property
    def F(self):
        return self.feats

    @F.setter
    def F(self, feats):
        self.feats = feats

    @property
    def C(self):
        return self.coords

    @property
    def s(self):
        return self.stride

    def to(self, device, non_blocking=True):
        self.feats = self.feats.to(device, non_blocking=non_blocking)
        self.coords = self.coords.to(device, non_blocking=non_blocking)
        return self

    def with_features(self, feats):
        result = SparseTensor(feats, self.coords, self.stride)
        result.maps = self.maps
        return result

    def __add__(self, other):
        return self.with_features(self.feats + other.feats)


def sparse_collate(inputs):
    coords = []
    for index, sample in enumerate(inputs):
        batch = sample.C.new_full((len(sample.C), 1), index)
        coords.append(torch.cat([sample.C, batch], dim=1))
    return SparseTensor(
        torch.cat([x.F for x in inputs]), torch.cat(coords), inputs[0].s
    )


def kernel_offsets(size, stride):
    ranges = [range(-n // 2 + 1, n // 2 + 1) for n in size]
    # TorchSparse stores odd kernels with x varying fastest.
    if math.prod(size) % 2:
        values = [(x, y, z) for z in ranges[2] for y in ranges[1] for x in ranges[0]]
    else:
        values = itertools.product(*ranges)
    return [[v[i] * stride[i] for i in range(3)] for v in values]


def neighbours(x, size, stride):
    key = (size, stride)
    if key in x.maps:
        return x.maps[key]
    coords = x.C
    if stride != (1, 1, 1):
        coords = coords.clone()
        step = coords.new_tensor([stride[i] * x.s[i] for i in range(3)])
        coords[:, :3] = torch.div(coords[:, :3], step, rounding_mode="floor") * step
        coords = torch.unique(coords[:, [3, 0, 1, 2]], dim=0)[:, [1, 2, 3, 0]]

    offsets = torch.tensor(
        kernel_offsets(size, x.s), device=coords.device, dtype=torch.int64
    )
    # Pack batch and xyz into a sortable key, including the kernel halo.
    lower = torch.minimum(x.C.min(0).values, coords.min(0).values).long()
    upper = torch.maximum(x.C.max(0).values, coords.max(0).values).long()
    lower[:3] += offsets.min(0).values.clamp(max=0)
    upper[:3] += offsets.max(0).values.clamp(min=0)
    extent = upper - lower + 1

    def encode(points):
        i, j, k, batch = (points.long() - lower).unbind(-1)
        return ((batch * extent[0] + i) * extent[1] + j) * extent[2] + k

    keys, order = encode(x.C).sort()
    maps = []
    for offset in offsets:
        query = coords.long().clone()
        query[:, :3] += offset
        target = encode(query)
        pos = torch.searchsorted(keys, target).clamp(max=len(keys) - 1)
        dst = torch.nonzero(keys[pos] == target).flatten()
        maps.append((order[pos[dst]], dst))
    x.maps[key] = coords, maps
    return coords, maps


class Conv3d(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size=3, stride=1):
        super().__init__()
        self.kernel_size = triple(kernel_size)
        self.stride = triple(stride)
        volume = math.prod(self.kernel_size)
        shape = (in_channels, out_channels)
        if volume > 1:
            shape = (volume, *shape)
        self.kernel = nn.Parameter(torch.empty(shape))
        bound = (in_channels * volume) ** -0.5
        nn.init.uniform_(self.kernel, -bound, bound)

    def forward(self, x):
        if self.kernel.ndim == 2:
            return x.with_features(x.F @ self.kernel)
        coords, maps = neighbours(x, self.kernel_size, self.stride)
        feats = x.F.new_zeros((len(coords), self.kernel.shape[-1]))
        for k, (src, dst) in enumerate(maps):
            feats.index_add_(0, dst, x.F[src] @ self.kernel[k])
        if self.stride == (1, 1, 1):
            return x.with_features(feats)
        return SparseTensor(
            feats, coords, tuple(x.s[i] * self.stride[i] for i in range(3))
        )


class GroupNorm(nn.GroupNorm):
    def forward(self, x):
        feats = torch.zeros_like(x.F)
        for batch in range(int(x.C[:, -1].max().item()) + 1):
            mask = x.C[:, -1] == batch
            values = x.F[mask].T.reshape(1, x.F.shape[1], -1)
            feats[mask] = super().forward(values).reshape(x.F.shape[1], -1).T
        return x.with_features(feats)


class ReLU(nn.ReLU):
    def forward(self, x):
        return x.with_features(super().forward(x.F))
