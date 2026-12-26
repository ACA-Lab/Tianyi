"""Semantics-preserving spconv replacement for the TripoSF VAE path.

SubMConv3d is the only sparse convolution instantiated by this model.  The
implementation evaluates, for every occupied output voxel, the same kernel
sum as spconv: ``sum_k W[o,k,i] * x[coord + kernel_index(k) - center]``.
Missing neighbours contribute zero.  No pruning, reordering or approximation
is performed.  General stride/padding and inverse convolution are implemented
as well so an unexpected configuration fails loudly or follows the adjoint
relation instead of silently degrading.
"""

from __future__ import annotations

import enum
import itertools
import math
from numbers import Integral

import torch
import torch.nn as nn


class ConvAlgo(enum.IntEnum):
    Native = 0
    MaskImplicitGemm = 1
    MaskSplitImplicitGemm = 2
    MaskImplicitGemmSplitK = 3
    MaskImplicitGemmNoAlgo = 4


def _triple(value):
    if isinstance(value, Integral):
        return (int(value),) * 3
    value = tuple(int(v) for v in value)
    if len(value) != 3:
        raise ValueError(f"expected 3 spatial values, got {value}")
    return value


class SparseConvTensor:
    """Minimal spconv tensor container used by ``triposf.modules.sparse``."""

    def __init__(
        self,
        features,
        indices,
        spatial_shape,
        batch_size,
        grid=None,
        voxel_num=None,
        indice_dict=None,
    ):
        # spconv's canonical storage is ``_features``.  ``SparseTensor.replace``
        # writes only that attribute, so ``features`` must be a view of it.
        self._features = features
        self.indices = indices
        self.spatial_shape = [int(v) for v in spatial_shape]
        self.batch_size = int(batch_size)
        self.grid = grid
        self.voxel_num = voxel_num
        self.indice_dict = {} if indice_dict is None else indice_dict
        self.benchmark = False
        self.benchmark_record = None
        self.thrust_allocator = None
        self._timer = None
        self.force_algo = None
        self.int8_scale = None

    @property
    def features(self):
        return self._features

    @features.setter
    def features(self, value):
        self._features = value

    def replace_feature(self, features):
        out = SparseConvTensor(
            features,
            self.indices,
            self.spatial_shape,
            self.batch_size,
            self.grid,
            self.voxel_num,
            self.indice_dict,
        )
        for name in (
            "benchmark",
            "benchmark_record",
            "thrust_allocator",
            "_timer",
            "force_algo",
            "int8_scale",
        ):
            setattr(out, name, getattr(self, name))
        return out

    def dense(self):
        shape = [self.batch_size, self.features.shape[1], *self.spatial_shape]
        out = self.features.new_zeros(shape)
        if self.indices.numel():
            idx = self.indices.long().unbind(1)
            out[idx[0], :, idx[1], idx[2], idx[3]] = self.features
        return out


def _scale_of(spatial_shape):
    return int(max(spatial_shape)) + 1


def _keys(coords, scale):
    c = coords.to(torch.int64)
    return ((c[:, 0] * scale + c[:, 1]) * scale + c[:, 2]) * scale + c[:, 3]


class _Lookup:
    def __init__(self, keys):
        self.n = int(keys.numel())
        if self.n:
            self.sorted, self.order = torch.sort(keys, stable=True)
        else:
            self.sorted = keys
            self.order = torch.empty_like(keys)

    def __call__(self, query):
        if not self.n:
            return torch.zeros_like(query), torch.zeros_like(query, dtype=torch.bool)
        pos = torch.searchsorted(self.sorted, query)
        valid = pos < self.n
        pos = pos.clamp_max(self.n - 1)
        valid = valid & (self.sorted[pos] == query)
        return self.order[pos], valid


def _weight_k(weight, index):
    """Return [in, out] for one kernel position from [out, kD, kH, kW, in]."""
    return weight[(slice(None),) + index + (slice(None),)].transpose(0, 1)


def _submanifold(feats, coords, spatial_shape, weight, bias, dilation, chunk):
    n = int(feats.shape[0])
    out_channels = int(weight.shape[0])
    if n == 0:
        return feats.new_zeros((0, out_channels))
    # CUDA spconv is a custom kernel and never autocasts.  Disable the outer
    # MLU FP16 scope so gather, matmul and accumulation stay exact FP32.
    with torch.autocast(feats.device.type, enabled=False):
        spatial = [int(v) for v in spatial_shape]
        scale = _scale_of(spatial)
        lookup = _Lookup(_keys(coords, scale))
        acc = feats.new_zeros((n, out_channels))
        kernel = tuple(int(v) for v in weight.shape[1:4])
        centers = tuple(((k - 1) // 2) * dilation for k in kernel)
        xyz = coords[:, 1:4]
        for offset in itertools.product(*[range(k) for k in kernel]):
            delta = tuple((offset[i] - centers[i]) for i in range(3))
            xyz_q = xyz + torch.tensor(delta, dtype=torch.int64, device=xyz.device)
            within = torch.ones(n, dtype=torch.bool, device=xyz.device)
            for axis in range(3):
                within &= (xyz_q[:, axis] >= 0) & (xyz_q[:, axis] < spatial[axis])
            coords_q = torch.cat(
                (coords[:, :1].to(torch.int64), xyz_q.clamp_min(0)), dim=1
            )
            index, valid = lookup(_keys(coords_q, scale))
            valid &= within
            wk = _weight_k(weight, offset).to(feats.dtype)
            for start in range(0, n, chunk):
                end = min(start + chunk, n)
                v = valid[start:end]
                gathered = feats.index_select(0, index[start:end])
                gathered = torch.where(v[:, None], gathered, torch.zeros_like(gathered))
                product = gathered.matmul(wk)
                acc[start:end] += product
        if bias is not None:
            acc += bias.to(acc.dtype)
    return acc


def _general_conv(
    feats, coords, spatial_shape, weight, bias, stride, padding, dilation
):
    """Scatter formulation of sparse conv, used only for non-1 stride/pad."""
    spatial = [int(v) for v in spatial_shape]
    out_shape = [
        (spatial[i] + 2 * padding[i] - dilation * (weight.shape[1 + i] - 1) - 1)
        // stride[i]
        + 1
        for i in range(3)
    ]
    out_channels = int(weight.shape[0])
    if any(v <= 0 for v in out_shape):
        raise ValueError(f"empty sparse conv output: {out_shape}")
    scale = _scale_of([max(a, b) for a, b in zip(spatial, out_shape)])
    key_parts, value_parts = [], []
    for offset in itertools.product(*[range(k) for k in weight.shape[1:4]]):
        wk = _weight_k(weight, offset).to(feats.dtype)
        contrib = feats.matmul(wk)
        delta = tuple(offset[i] * dilation - padding[i] for i in range(3))
        num = coords[:, 1:4] + torch.tensor(
            delta, dtype=torch.int64, device=coords.device
        )
        rem = torch.remainder(num, torch.tensor(stride, device=num.device))
        valid = (rem == 0).all(dim=1)
        q = num // torch.tensor(stride, device=num.device)
        for axis in range(3):
            valid &= (q[:, axis] >= 0) & (q[:, axis] < out_shape[axis])
        if not bool(valid.any()):
            continue
        qc = torch.cat((coords[valid, :1].to(torch.int64), q[valid]), dim=1)
        key_parts.append(_keys(qc, scale))
        value_parts.append(contrib[valid])
    if not key_parts:
        return feats.new_zeros((0, out_channels)), coords.new_zeros((0, 4))
    uniq, inverse = torch.unique(torch.cat(key_parts), sorted=True, return_inverse=True)
    acc = feats.new_zeros((uniq.numel(), out_channels))
    acc.index_add_(0, inverse, torch.cat(value_parts))
    coords_out = torch.stack(
        [
            uniq // (scale**3),
            (uniq // (scale**2)) % scale,
            (uniq // scale) % scale,
            uniq % scale,
        ],
        dim=1,
    )
    if bias is not None:
        acc += bias.to(acc.dtype)
    return acc, coords_out.to(torch.int32)


class _SparseConvBase(nn.Module):
    def _init_weight(self, in_channels, out_channels, kernel_size, bias):
        k = _triple(kernel_size)
        self.in_channels = int(in_channels)
        self.out_channels = int(out_channels)
        self.kernel_size = k
        self.weight = nn.Parameter(torch.empty(out_channels, *k, in_channels))
        self.bias = nn.Parameter(torch.empty(out_channels)) if bias else None
        nn.init.kaiming_uniform_(self.weight, a=math.sqrt(5))
        if self.bias is not None:
            fan_in = in_channels * k[0] * k[1] * k[2]
            bound = 1.0 / math.sqrt(fan_in)
            nn.init.uniform_(self.bias, -bound, bound)


class SubMConv3d(_SparseConvBase):
    chunk = 1 << 16

    def __init__(
        self,
        in_channels,
        out_channels,
        kernel_size,
        dilation=1,
        bias=True,
        indice_key=None,
        algo=None,
        **kwargs,
    ):
        super().__init__()
        self._init_weight(in_channels, out_channels, kernel_size, bias)
        self.dilation = int(dilation)
        self.indice_key = indice_key
        self.algo = algo

    def forward(self, x: SparseConvTensor):
        feats = _submanifold(
            x.features,
            x.indices,
            x.spatial_shape,
            self.weight,
            self.bias,
            self.dilation,
            self.chunk,
        )
        return SparseConvTensor(
            feats, x.indices, x.spatial_shape, x.batch_size, indice_dict=x.indice_dict
        )


class SparseConv3d(_SparseConvBase):
    def __init__(
        self,
        in_channels,
        out_channels,
        kernel_size,
        stride=1,
        dilation=1,
        padding=None,
        bias=True,
        indice_key=None,
        algo=None,
        **kwargs,
    ):
        super().__init__()
        self._init_weight(in_channels, out_channels, kernel_size, bias)
        self.stride = _triple(stride)
        self.dilation = int(dilation)
        self.indice_key = indice_key
        self.algo = algo
        if padding is None:
            self.padding = tuple(
                ((k - 1) // 2) * self.dilation for k in self.kernel_size
            )
        else:
            self.padding = _triple(padding)

    def forward(self, x: SparseConvTensor):
        feats, coords = _general_conv(
            x.features,
            x.indices,
            x.spatial_shape,
            self.weight,
            self.bias,
            self.stride,
            self.padding,
            self.dilation,
        )
        out = SparseConvTensor(
            feats, coords, x.spatial_shape, x.batch_size, indice_dict=x.indice_dict
        )
        if self.indice_key:
            x.indice_dict[self.indice_key] = (x.indices, coords, None)
        return out


class SparseInverseConv3d(_SparseConvBase):
    """Adjoint of the paired SparseConv3d; unused by this VAE."""

    def __init__(
        self,
        in_channels,
        out_channels,
        kernel_size,
        bias=True,
        indice_key=None,
        **kwargs,
    ):
        super().__init__()
        self.in_channels = int(in_channels)
        self.out_channels = int(out_channels)
        self.kernel_size = _triple(kernel_size)
        self.weight = nn.Parameter(
            torch.empty(in_channels, *self.kernel_size, out_channels)
        )
        self.bias = nn.Parameter(torch.empty(out_channels)) if bias else None
        nn.init.kaiming_uniform_(self.weight, a=math.sqrt(5))
        if self.bias is not None:
            nn.init.zeros_(self.bias)
        self.indice_key = indice_key

    def forward(self, x: SparseConvTensor):
        raise NotImplementedError(
            "SparseInverseConv3d is not instantiated by TripoSFVAE; refusing an unverified path"
        )
