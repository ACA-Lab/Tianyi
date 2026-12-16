"""Stride-one TorchSparse convolutions for Direct3D-S2 on C500."""

from itertools import product

import torch
from torchsparse import SparseTensor
from torchsparse.utils import make_ntuple


def _neighbors(coords):
    """Map each kernel offset to occupied input and output rows in TorchSparse order."""
    coords = coords.long()
    base = int(coords[:, 1:].max()) + 3
    batch, z, y, x = coords.unbind(1)
    keys = ((batch * base + z) * base + y) * base + x
    offsets = list(product(range(-1, 2), repeat=3))
    neighbors = [keys + (dz * base + dy) * base + dx for dz, dy, dx in offsets]
    # Leave space on both sides of each axis so empty neighbors never wrap.
    unique, inverse = torch.unique(torch.cat([keys, *neighbors]), return_inverse=True)
    inverse = inverse.view(-1, len(keys))
    rows = torch.full_like(unique, -1)
    rows.scatter_(0, inverse[0], torch.arange(len(coords), device=coords.device))
    for index in inverse[1:]:
        source = rows.index_select(0, index)
        dest = (source >= 0).nonzero().flatten()
        yield source.index_select(0, dest), dest


def conv3d(input, weight, kernel_size, bias=None, stride=1, **kwargs):
    size = make_ntuple(kernel_size, 3)
    if make_ntuple(stride, 3) != (1, 1, 1) or kwargs.get("transposed"):
        raise ValueError("Direct3D-S2 uses stride-one submanifold convolutions")
    if size == (1, 1, 1):
        features = input.feats @ weight.reshape(input.feats.size(1), -1)
    elif size == (3, 3, 3):
        features = input.feats.new_zeros((len(input.coords), weight.size(-1)))
        for kernel, (source, dest) in zip(weight, _neighbors(input.coords)):
            if len(dest):
                features.index_add_(
                    0, dest, input.feats.index_select(0, source) @ kernel
                )
    else:
        raise ValueError(f"Unsupported sparse kernel size {size}")
    if bias is not None:
        features = features + bias
    return SparseTensor(features, input.coords, input.stride, input.spatial_range)
