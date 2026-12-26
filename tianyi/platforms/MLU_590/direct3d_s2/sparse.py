"""Submanifold convolutions on the occupied voxels of a Direct3D-S2 grid."""

import math

import torch
from torch import nn


def make_ntuple(value, ndim: int):
    if isinstance(value, (tuple, list)):
        result = tuple(int(item) for item in value)
        if len(result) != ndim:
            raise ValueError(f"expected {ndim} tuple values, got {result}")
        return result
    return (int(value),) * ndim


class _Caches:
    def __init__(self):
        self.kmaps = {}
        self.hashmaps = {}
        self.cmaps = {}


class SparseTensor:
    def __init__(self, feats, coords, stride=1, spatial_range=None, **kwargs):
        self.feats = feats
        self.coords = coords
        self.stride = (
            tuple(stride)
            if isinstance(stride, (tuple, list))
            else (stride, stride, stride)
        )
        self.spatial_range = spatial_range
        self._caches = _Caches()

    @property
    def F(self):
        return self.feats

    @F.setter
    def F(self, value):
        self.feats = value

    @property
    def C(self):
        return self.coords

    @C.setter
    def C(self, value):
        self.coords = value

    def cpu(self):
        self.feats = self.feats.cpu()
        self.coords = self.coords.cpu()
        return self

    def to(self, device, non_blocking=True):
        self.feats = self.feats.to(device, non_blocking=non_blocking)
        self.coords = self.coords.to(device, non_blocking=non_blocking)
        return self

    def half(self):
        self.feats = self.feats.half()
        return self

    def detach(self):
        self.feats = self.feats.detach()
        self.coords = self.coords.detach()
        return self

    def dense(self):
        if self.spatial_range is None:
            raise ValueError("spatial_range is required for dense conversion")
        batch, d, h, w = self.spatial_range
        result = self.feats.new_zeros((batch, d, h, w, self.feats.shape[-1]))
        indices = tuple(self.coords.to(torch.long).unbind(dim=1))
        result[indices] = self.feats
        return result.permute(0, 4, 1, 2, 3)


def validate_sparse(feats: torch.Tensor, coords: torch.Tensor) -> None:
    if feats.ndim != 2 or coords.ndim != 2 or coords.shape[1] != 4:
        raise ValueError("expected feats [N,C] and coords [N,4]")
    if feats.shape[0] != coords.shape[0]:
        raise ValueError("feature and coordinate counts differ")
    if coords.dtype != torch.int32:
        raise ValueError("TorchSparse coordinates must be int32")
    if feats.shape[0] == 0:
        raise ValueError("empty sparse tensors are not supported")
    if not bool((coords[:, 1:] >= 0).all().item()):
        raise ValueError("negative coordinates are unsupported")
    if not bool((coords[1:, 0] >= coords[:-1, 0]).all().item()):
        raise ValueError("batch groups must be contiguous and nondecreasing")
    unique_count = torch.unique(coords, dim=0).shape[0]
    if unique_count != coords.shape[0]:
        raise ValueError("duplicate sparse coordinates are not supported")


def _coordinate_keys(coords: torch.Tensor, base: int) -> torch.Tensor:
    values = coords.to(torch.int64)
    batch, z, y, x = values.unbind(dim=1)
    return ((batch * base + z) * base + y) * base + x


def _base_for(coords: torch.Tensor, spatial_range, radius: int) -> int:
    maxima = [int(value) for value in coords[:, 1:].max(dim=0).values.tolist()]
    dimensions = [value + 1 for value in maxima]
    if spatial_range is not None:
        range_values = tuple(int(value) for value in spatial_range)
        if len(range_values) == 4:
            range_values = range_values[1:]
        if len(range_values) != 3:
            raise ValueError(
                "spatial_range must contain batch and three spatial dimensions"
            )
        dimensions = [max(dimensions[index], range_values[index]) for index in range(3)]
    base = max(dimensions) + radius + 1
    batch_max = int(coords[:, 0].max().item())
    if (batch_max + 1) * base**3 >= 2**63:
        raise OverflowError("coordinate signature would overflow int64")
    return base


def build_subm_kernel_map(
    coords: torch.Tensor,
    kernel_size: int = 3,
    spatial_range=None,
) -> dict:
    validate_sparse(torch.empty((coords.shape[0], 1), device=coords.device), coords)
    kernel_size = int(kernel_size)
    if kernel_size != 3:
        raise ValueError("Expected a 1x1 or 3x3 sparse kernel")
    radius = kernel_size // 2
    base = _base_for(coords, spatial_range, radius)
    input_keys = _coordinate_keys(coords, base)
    # TorchSparse stores the kernel in z, y, x order.
    offsets = [
        (z, y, x)
        for z in range(-radius, radius + 1)
        for y in range(-radius, radius + 1)
        for x in range(-radius, radius + 1)
    ]
    coords_long = coords.to(torch.int64)
    key_segments = []
    segment_meta = []
    range_values = None
    if spatial_range is not None:
        range_values = tuple(int(value) for value in spatial_range)
        if len(range_values) == 4:
            range_values = range_values[1:]
    for weight_index, (dz, dy, dx) in enumerate(offsets):
        neighbor = coords_long.clone()
        neighbor[:, 1] += dz
        neighbor[:, 2] += dy
        neighbor[:, 3] += dx
        valid = torch.ones(coords.shape[0], dtype=torch.bool, device=coords.device)
        for axis in range(3):
            valid &= neighbor[:, axis + 1] >= 0
            if range_values is not None:
                valid &= neighbor[:, axis + 1] < range_values[axis]
        dest = torch.nonzero(valid, as_tuple=False).flatten()
        if dest.numel() == 0:
            continue
        selected = neighbor.index_select(0, dest)
        keys = _coordinate_keys(selected, base)
        key_segments.append(keys)
        segment_meta.append((weight_index, dz, dy, dx, dest))

    all_keys = torch.cat([input_keys] + key_segments, dim=0)
    _, inverse = torch.unique(all_keys, sorted=True, return_inverse=True)
    input_inverse = inverse[: coords.shape[0]]
    id_to_input = torch.full(
        (int(inverse.max().item()) + 1,), -1, dtype=torch.int64, device=coords.device
    )
    id_to_input.scatter_(
        0,
        input_inverse,
        torch.arange(coords.shape[0], dtype=torch.int64, device=coords.device),
    )

    edges = []
    cursor = coords.shape[0]
    for weight_index, dz, dy, dx, dest in segment_meta:
        count = dest.numel()
        neighbor_ids = inverse[cursor : cursor + count]
        source = id_to_input.index_select(0, neighbor_ids)
        cursor += count
        matched = source >= 0
        if bool(matched.any().item()):
            edges.append(
                {
                    "weight_index": weight_index,
                    "offset": (dz, dy, dx),
                    "dest": dest[matched],
                    "src": source[matched],
                }
            )
    return {
        "coords": coords,
        "base": base,
        "edges": edges,
        "candidate_pairs": sum(item["dest"].numel() for item in edges),
        "kernel_size": (kernel_size, kernel_size, kernel_size),
    }


def subm_conv3d(
    feats: torch.Tensor,
    coords: torch.Tensor,
    weight: torch.Tensor,
    bias: torch.Tensor | None = None,
    kernel_size: int = 3,
    spatial_range=None,
) -> torch.Tensor:
    validate_sparse(feats, coords)
    kernel_size = int(kernel_size)
    if kernel_size == 1:
        effective = (
            weight.squeeze(0) if weight.ndim == 3 and weight.shape[0] == 1 else weight
        )
        if effective.ndim != 2 or effective.shape[0] != feats.shape[1]:
            raise ValueError("invalid 1x1 kernel shape")
        output = torch.matmul(feats, effective)
    elif kernel_size == 3:
        if (
            weight.ndim != 3
            or weight.shape[0] != 27
            or weight.shape[1] != feats.shape[1]
        ):
            raise ValueError("expected 3x3 kernel [27,Cin,Cout]")
        kmap = build_subm_kernel_map(coords, kernel_size=3, spatial_range=spatial_range)
        output = torch.zeros(
            (feats.shape[0], weight.shape[2]), dtype=feats.dtype, device=feats.device
        )
        for edge in kmap["edges"]:
            contribution = torch.matmul(
                feats.index_select(0, edge["src"]), weight[edge["weight_index"]]
            )
            output.index_add_(0, edge["dest"], contribution)
    else:
        raise ValueError("Expected a 1x1 or 3x3 sparse kernel")
    if bias is not None:
        output = output + bias
    return output


def conv3d(
    input,
    weight,
    kernel_size,
    bias=None,
    stride=1,
    padding=0,
    dilation=1,
    config=None,
    transposed=False,
    generative=False,
    training=False,
):
    if transposed or generative:
        raise NotImplementedError(
            "Transposed and generative convolutions are unsupported"
        )
    kernel = make_ntuple(kernel_size, 3)
    strides = make_ntuple(stride, 3)
    if any(value != 1 for value in strides):
        raise NotImplementedError("Expected stride 1")
    if kernel not in ((1, 1, 1), (3, 3, 3)):
        raise NotImplementedError("Expected a 1x1 or 3x3 sparse kernel")
    feats = subm_conv3d(
        input.feats,
        input.coords,
        weight,
        bias,
        kernel_size=kernel[0],
        spatial_range=input.spatial_range,
    )
    return SparseTensor(
        feats, input.coords, stride=input.stride, spatial_range=input.spatial_range
    )


class Conv3d(nn.Module):
    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        kernel_size=3,
        stride=1,
        padding=0,
        dilation=1,
        bias: bool = False,
        transposed: bool = False,
        generative: bool = False,
        config=None,
    ):
        super().__init__()
        if transposed or generative:
            raise NotImplementedError(
                "Transposed and generative convolutions are unsupported"
            )
        self.in_channels = int(in_channels)
        self.out_channels = int(out_channels)
        self.kernel_size = (
            (int(kernel_size),) * 3
            if not isinstance(kernel_size, (tuple, list))
            else tuple(kernel_size)
        )
        self.stride = (
            (int(stride),) * 3
            if not isinstance(stride, (tuple, list))
            else tuple(stride)
        )
        self.dilation = int(dilation)
        if any(value != 1 for value in self.stride):
            raise NotImplementedError("Expected stride 1")
        if self.kernel_size not in ((1, 1, 1), (3, 3, 3)):
            raise NotImplementedError("Expected a 1x1 or 3x3 sparse kernel")
        volume = math.prod(self.kernel_size)
        self.kernel = nn.Parameter(
            torch.zeros(volume, in_channels, out_channels)
            if volume > 1
            else torch.zeros(in_channels, out_channels)
        )
        self.bias = nn.Parameter(torch.zeros(out_channels)) if bias else None
        self.reset_parameters()

    def reset_parameters(self):
        std = 1 / math.sqrt(self.in_channels * math.prod(self.kernel_size))
        self.kernel.data.uniform_(-std, std)
        if self.bias is not None:
            self.bias.data.uniform_(-std, std)

    def forward(self, input):
        return conv3d(
            input,
            self.kernel,
            self.kernel_size,
            self.bias,
            self.stride,
            dilation=self.dilation,
        )
