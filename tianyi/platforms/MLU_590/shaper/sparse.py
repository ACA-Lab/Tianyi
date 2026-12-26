"""ShapeR sparse convolutions with the legacy TorchSparse kernel order."""

import itertools
import math
from types import SimpleNamespace

import torch
from torch import nn


def triple(x):
    return (x, x, x) if isinstance(x, int) else tuple(x)


class SparseTensor:
    def __init__(self, feats, coords, stride=1):
        self.feats, self.coords, self.stride = feats, coords, triple(stride)
        self.cmaps, self.kmaps = {}, {}

    F = property(lambda s: s.feats, lambda s, v: setattr(s, "feats", v))
    C = property(lambda s: s.coords, lambda s, v: setattr(s, "coords", v))
    s = property(lambda s: s.stride)

    def to(self, device, non_blocking=True):
        self.feats = self.feats.to(device, non_blocking=non_blocking)
        self.coords = self.coords.to(device, non_blocking=non_blocking)
        return self

    def __add__(self, other):
        return output(self, self.F + other.F)


def output(x, feats, coords=None, stride=None):
    y = SparseTensor(
        feats, x.C if coords is None else coords, x.s if stride is None else stride
    )
    y.cmaps, y.kmaps = x.cmaps, x.kmaps
    return y


def sparse_collate(inputs):
    coords, feats = [], []
    for b, x in enumerate(inputs):
        assert x.s == inputs[0].s
        coords.append(
            torch.cat(
                [x.C, torch.full((len(x.C), 1), b, dtype=x.C.dtype, device=x.C.device)],
                1,
            )
        )
        feats.append(x.F)
    return SparseTensor(torch.cat(feats), torch.cat(coords), inputs[0].s)


def kernel_offsets(size, tensor_stride):
    ranges = [range(-n // 2 + 1, n // 2 + 1) for n in size]
    # Original legacy layout reverses nesting for odd volumes.
    if size[0] * size[1] * size[2] % 2:
        values = [(x, y, z) for z in ranges[2] for y in ranges[1] for x in ranges[0]]
    else:
        values = list(itertools.product(*ranges))
    return [[v[i] * tensor_stride[i] for i in range(3)] for v in values]


def neighbour_maps(x, size, stride):
    assert x.C.device.type == "mlu"
    key = (x.s, size, stride, (1, 1, 1))
    if key in x.kmaps:
        return x.kmaps[key]
    coords = x.C
    if stride != (1, 1, 1):
        coords = coords.clone()
        step = torch.tensor(
            [stride[i] * x.s[i] for i in range(3)],
            dtype=coords.dtype,
            device=coords.device,
        )
        coords[:, :3] = torch.div(coords[:, :3], step, rounding_mode="floor") * step
        coords = torch.unique(coords[:, [3, 0, 1, 2]], dim=0)[:, [1, 2, 3, 0]]
    offsets = torch.tensor(
        kernel_offsets(size, x.s), device=coords.device, dtype=torch.int64
    )
    # Collision-free mixed-radix encoding, including negative coordinates/batches.
    lower = torch.minimum(x.C.min(0).values, coords.min(0).values).long()
    upper = torch.maximum(x.C.max(0).values, coords.max(0).values).long()
    lower[:3] += torch.minimum(
        offsets.min(0).values, torch.zeros(3, device=coords.device, dtype=torch.int64)
    )
    upper[:3] += torch.maximum(
        offsets.max(0).values, torch.zeros(3, device=coords.device, dtype=torch.int64)
    )
    extent = upper - lower + 1
    if math.prod(extent.tolist()) >= 2**31:
        raise OverflowError("Sparse coordinate keys exceed the MLU index range")

    def encode(c):
        c = c.long() - lower
        return ((c[..., 3] * extent[0] + c[..., 0]) * extent[1] + c[..., 1]) * extent[
            2
        ] + c[..., 2]

    keys, order = encode(x.C).sort()
    maps = []
    for k in range(len(offsets)):
        query = coords.long().clone()
        query[:, :3] += offsets[k]
        q = encode(query)
        pos = torch.searchsorted(keys, q).clamp(max=len(keys) - 1)
        dst = torch.nonzero(keys[pos] == q).flatten()
        maps.append((order[pos[dst]], dst))
    result = (coords, maps)
    x.kmaps[key] = result
    return result


class Conv3d(nn.Module):
    def __init__(
        self,
        in_channels,
        out_channels,
        kernel_size=3,
        stride=1,
        dilation=1,
        bias=False,
        transposed=False,
    ):
        super().__init__()
        self.kernel_size, self.stride = triple(kernel_size), triple(stride)
        if transposed or triple(dilation) != (1, 1, 1):
            raise ValueError("ShapeR only uses regular convolutions with unit dilation")
        assert self.kernel_size in [(1, 1, 1), (2, 2, 2), (3, 3, 3), (7, 7, 7)]
        assert self.stride in [(1, 1, 1), (2, 2, 2)]
        volume = self.kernel_size[0] ** 3
        self.kernel = nn.Parameter(
            torch.empty(
                (volume, in_channels, out_channels)
                if volume > 1
                else (in_channels, out_channels)
            )
        )
        nn.init.uniform_(
            self.kernel,
            -((in_channels * volume) ** -0.5),
            (in_channels * volume) ** -0.5,
        )
        self.bias = nn.Parameter(torch.zeros(out_channels)) if bias else None

    def forward(self, x):
        assert x.F.device.type == x.C.device.type == self.kernel.device.type == "mlu"
        if self.kernel_size == (1, 1, 1) and self.stride == (1, 1, 1):
            coords, feats = x.C, x.F @ self.kernel
        else:
            coords, maps = neighbour_maps(x, self.kernel_size, self.stride)
            feats = torch.zeros(
                (len(coords), self.kernel.shape[-1]), device=x.F.device, dtype=x.F.dtype
            )
            for k, (src, dst) in enumerate(maps):
                feats.index_add_(0, dst, x.F[src] @ self.kernel[k])
        if self.bias is not None:
            feats = feats + self.bias
        return output(
            x, feats, coords, tuple(x.s[i] * self.stride[i] for i in range(3))
        )


class GroupNorm(nn.GroupNorm):
    def forward(self, x):
        assert x.F.device.type == x.C.device.type == self.weight.device.type == "mlu"
        feats = torch.zeros_like(x.F)
        for b in range(int(x.C[:, -1].max().item()) + 1):
            mask = x.C[:, -1] == b
            a = x.F[mask].T.reshape(1, x.F.shape[1], -1)
            feats[mask] = super().forward(a).reshape(x.F.shape[1], -1).T
        return output(x, feats)


class ReLU(nn.ReLU):
    def forward(self, x):
        assert x.F.device.type == "mlu"
        return output(x, super().forward(x.F))


spnn = SimpleNamespace(Conv3d=Conv3d, GroupNorm=GroupNorm, ReLU=ReLU)
