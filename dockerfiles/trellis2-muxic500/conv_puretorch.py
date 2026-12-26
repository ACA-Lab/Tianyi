"""Submanifold sparse convolution for TRELLIS.2 on MetaX."""

import math

import torch
import torch.nn as nn

from .. import SparseTensor


def _init(
    self,
    in_channels,
    out_channels,
    kernel_size,
    stride=1,
    dilation=1,
    padding=None,
    bias=True,
    indice_key=None,
):
    if stride != 1 or padding is not None:
        raise NotImplementedError(
            "conv_puretorch: only submanifold convs (stride=1, padding=None) "
            "exist on the TRELLIS.2 inference path (same contract as the "
            "flex_gemm backend)"
        )
    self.in_channels = in_channels
    self.out_channels = out_channels
    self.kernel_size = (
        tuple(kernel_size)
        if isinstance(kernel_size, (list, tuple))
        else (kernel_size,) * 3
    )
    self.stride = tuple(stride) if isinstance(stride, (list, tuple)) else (stride,) * 3
    self.dilation = (
        tuple(dilation) if isinstance(dilation, (list, tuple)) else (dilation,) * 3
    )

    self.weight = nn.Parameter(
        torch.empty((out_channels, in_channels, *self.kernel_size))
    )
    if bias:
        self.bias = nn.Parameter(torch.empty(out_channels))
    else:
        self.register_parameter("bias", None)
    torch.nn.init.kaiming_uniform_(self.weight, a=math.sqrt(5))
    if self.bias is not None:
        fan_in, _ = torch.nn.init._calculate_fan_in_and_fan_out(self.weight)
        if fan_in != 0:
            bound = 1 / math.sqrt(fan_in)
            torch.nn.init.uniform_(self.bias, -bound, bound)
    # same permute as conv_flex_gemm: (Co, Ci, Kd, Kh, Kw) -> (Co, Kd, Kh, Kw, Ci)
    self.weight = nn.Parameter(self.weight.permute(0, 2, 3, 4, 1).contiguous())


def sparse_conv3d_init(self, *a, **k):
    _init(self, *a, **k)


def _neighbor_index(x: SparseTensor, kernel_size, dilation):
    """(N, K^3) int64 neighbor row indices, -1 where absent (cached)."""
    Kd, Kh, Kw = kernel_size
    cache_key = f"puretorch_neighbors_{Kw}x{Kh}x{Kd}_dilation{dilation}"
    cached = x.get_spatial_cache(cache_key)
    if cached is not None:
        return cached
    coords = x.coords.to(torch.int64)
    base = ((coords[:, 0] * 1024 + coords[:, 1]) * 1024 + coords[:, 2]) * 1024 + coords[
        :, 3
    ]
    order = torch.argsort(base)
    sorted_keys = base[order]
    N = coords.shape[0]
    offs = [(kd, kh, kw) for kd in range(Kd) for kh in range(Kh) for kw in range(Kw)]
    idx = torch.empty((N, len(offs)), dtype=torch.int64, device=coords.device)
    cd, ch, cw = dilation
    for ci, (kd, kh, kw) in enumerate(offs):
        probe_coords = coords.clone()
        probe_coords[:, 1] += (kd - Kd // 2) * cd
        probe_coords[:, 2] += (kh - Kh // 2) * ch
        probe_coords[:, 3] += (kw - Kw // 2) * cw
        probe = (
            (probe_coords[:, 0] * 1024 + probe_coords[:, 1]) * 1024 + probe_coords[:, 2]
        ) * 1024 + probe_coords[:, 3]
        pos = torch.searchsorted(sorted_keys, probe)
        pos_c = pos.clamp(max=max(N - 1, 0))
        hit = sorted_keys[pos_c] == probe
        col = torch.full((N,), -1, dtype=torch.int64, device=coords.device)
        col[hit] = order[pos_c][hit]
        idx[:, ci] = col
    x.register_spatial_cache(cache_key, idx)
    return idx


def sparse_conv3d_forward(self, x: SparseTensor) -> SparseTensor:
    Co, Kd, Kh, Kw, Ci = self.weight.shape
    idx = _neighbor_index(x, (Kd, Kh, Kw), self.dilation)
    feats = x.feats
    out_dtype = feats.dtype
    acc = torch.zeros((feats.shape[0], Co), device=feats.device, dtype=torch.float32)
    w = self.weight.to(feats.dtype).float()
    features = feats.float()
    for kd in range(Kd):
        for kh in range(Kh):
            for kw in range(Kw):
                col = idx[:, kd * Kh * Kw + kh * Kw + kw]
                present = col >= 0
                if present.any():
                    acc[present] += features[col[present]] @ w[:, kd, kh, kw].t()
    result = acc.to(out_dtype)
    if self.bias is not None:
        result = result + self.bias.to(out_dtype)
    return x.replace(result)


def sparse_inverse_conv3d_init(self, *a, **k):
    raise NotImplementedError(
        "conv_puretorch: SparseInverseConv3d not implemented (flex_gemm "
        "backend raises identically; not on the inference path)"
    )


def sparse_inverse_conv3d_forward(self, x: SparseTensor) -> SparseTensor:
    raise NotImplementedError("conv_puretorch: SparseInverseConv3d forward")
