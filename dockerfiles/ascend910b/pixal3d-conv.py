"""Gather each 3D neighborhood and reduce all offsets in one NPU matrix product."""

import math

import torch
import torch.nn as nn

from .. import SparseTensor


def sparse_conv3d_init(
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
            "are supported"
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


def _neighbor_index(x: SparseTensor, kernel_size, dilation):
    """(N, K^3) int64 neighbor row indices, -1 where absent (cached)."""
    Kd, Kh, Kw = kernel_size
    cache_key = f"puretorch_neighbors_{Kw}x{Kh}x{Kd}_dilation{dilation}"
    cached = x.get_spatial_cache(cache_key)
    if cached is not None:
        return cached
    coords = x.coords.to(device="cpu", dtype=torch.int64)
    base = ((coords[:, 0] * 1024 + coords[:, 1]) * 1024 + coords[:, 2]) * 1024 + coords[
        :, 3
    ]
    order = torch.argsort(base, stable=True)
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
        hit = (sorted_keys[pos_c] == probe) & (
            coords[order[pos_c]] == probe_coords
        ).all(-1)
        col = torch.full((N,), -1, dtype=torch.int64, device=coords.device)
        col[hit] = order[pos_c][hit]
        idx[:, ci] = col
    idx = idx.to(x.feats.device)
    x.register_spatial_cache(cache_key, idx)
    return idx


def sparse_conv3d_forward(self, x: SparseTensor) -> SparseTensor:
    Co, Kd, Kh, Kw, Ci = self.weight.shape
    idx = _neighbor_index(x, (Kd, Kh, Kw), self.dilation)
    feats = x.feats
    # Each output row uses all 27 offsets. One GEMM sums K and C before
    # converting the accumulator to the activation dtype.
    W = self.weight.to(feats.dtype).reshape(Co, -1)
    bias = None if self.bias is None else self.bias.to(feats.dtype)
    out = feats.new_empty((len(feats), Co))
    block = max(512, min(32768, 2**24 // W.shape[1]))
    for i in range(0, len(feats), block):
        index = idx[i : i + block].reshape(-1)
        rows = feats.index_select(0, index.clamp_min(0).int())
        rows = rows.masked_fill((index < 0)[:, None], 0).reshape(-1, W.shape[1])
        out[i : i + block] = torch.nn.functional.linear(rows, W, bias)
    return x.replace(out)


def sparse_inverse_conv3d_init(self, *a, **k):
    raise NotImplementedError("Pixal3D uses submanifold convolutions only")


def sparse_inverse_conv3d_forward(self, x: SparseTensor) -> SparseTensor:
    raise NotImplementedError("conv_puretorch: SparseInverseConv3d forward")
