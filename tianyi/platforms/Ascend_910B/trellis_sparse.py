"""Submanifold convolutions for the TRELLIS mesh decoder."""

from itertools import product

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F


def neighbors(coords):
    points = coords.cpu().numpy().astype(np.int64)
    shape = tuple(points.max(axis=0) + [1, 3, 3, 3])
    centers = np.ravel_multi_index((points + [0, 1, 1, 1]).T, shape)
    # Missing neighbors index the single zero row appended to the features.
    lookup = np.full(np.prod(shape), len(points), dtype=np.int32)
    lookup[centers] = np.arange(len(points))
    strides = [shape[2] * shape[3], shape[3], 1]
    offsets = np.array(list(product(range(-1, 2), repeat=3))) @ strides
    return torch.from_numpy(lookup[centers[:, None] + offsets]).long()


class SparseConv3d(nn.Module):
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
    ):
        super().__init__()
        if (
            stride != 1
            or dilation != 1
            or padding is not None
            or kernel_size not in (1, 3)
        ):
            raise ValueError(
                "TRELLIS requires stride-one submanifold kernels of size 1 or 3"
            )
        # Keep spconv's checkpoint layout (out, z, y, x, in).
        self.conv = nn.Module()
        shape = (out_channels, kernel_size, kernel_size, kernel_size, in_channels)
        self.conv.weight = nn.Parameter(torch.empty(shape))
        self.conv.bias = nn.Parameter(torch.empty(out_channels)) if bias else None

    def forward(self, x):
        weight = self.conv.weight.flatten(1)
        if self.conv.weight.size(1) == 1:
            return x.replace(F.linear(x.feats, weight, self.conv.bias))

        cached = x.get_spatial_cache("subm3")
        if cached is None or cached[0] is not x.coords:
            indices = neighbors(x.coords).to(x.device)
            x.register_spatial_cache("subm3", (x.coords, indices))
        else:
            indices = cached[1]

        features = F.pad(x.feats, (0, 0, 0, 1))
        output = []
        for block in indices.split(2048):
            values = features.index_select(0, block.flatten()).reshape(len(block), -1)
            output.append(F.linear(values, weight, self.conv.bias))
        return x.replace(torch.cat(output))
