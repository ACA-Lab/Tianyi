"""Point pooling and submanifold convolutions for a single TripoSF mesh."""

from dataclasses import dataclass
from itertools import product

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn


def scatter_mean(src, index, out):
    ids = index.flatten()
    sums = out.new_zeros(out.shape[-1], src.shape[1])
    sums.index_add_(0, ids, src[0].T.contiguous())
    counts = torch.bincount(ids.cpu(), minlength=len(sums)).clamp_min_(1)
    sums.div_(counts.float().to(src.device)[:, None])
    return sums.T.unsqueeze(0)


@dataclass
class SparseConvTensor:
    features: torch.Tensor
    indices: torch.Tensor
    neighbors: torch.Tensor | None = None

    def replace(self, features, indices=None):
        if indices is None:
            return SparseConvTensor(features, self.indices, self.neighbors)
        return SparseConvTensor(features, indices)


def neighbor_indices(coords):
    # Index zero supplies padding for missing cells and the one-cell border.
    xyz = coords[:, 1:].cpu().numpy().astype(np.int32)
    xyz = xyz - xyz.min(0) + 1
    shape = xyz.max(0) + 2
    if shape.max() > 270:
        raise ValueError(f"TripoSF convolution grid exceeds the chunk bounds {shape}")
    _, height, width = shape
    lookup = np.zeros(np.prod(shape), dtype=np.int32)
    cells = (xyz[:, 0] * height + xyz[:, 1]) * width + xyz[:, 2]
    lookup[cells] = np.arange(1, len(xyz) + 1, dtype=np.int32)
    if np.count_nonzero(lookup) != len(cells):
        raise ValueError("Duplicate voxel coordinates")
    offsets = np.array(
        [(i * height + j) * width + k for i, j, k in product(range(-1, 2), repeat=3)],
        dtype=np.int32,
    )
    return torch.from_numpy(lookup[cells[:, None] + offsets]).to(coords.device)


class SubMConv3d(nn.Module):
    def __init__(
        self, in_channels, out_channels, kernel_size, dilation, bias, indice_key, algo
    ):
        super().__init__()
        if kernel_size not in (1, 3) or dilation != 1 or not bias:
            raise ValueError("Expected a biased 1³ or 3³ TripoSF convolution")
        self.out_channels = out_channels
        self.weight = nn.Parameter(
            torch.empty(
                out_channels, kernel_size, kernel_size, kernel_size, in_channels
            )
        )
        self.bias = nn.Parameter(torch.empty(out_channels))

    def forward(self, x):
        features = x.features
        weight = self.weight.flatten(1)
        with torch.autocast(features.device.type, enabled=False):
            if self.weight.shape[1] == 1:
                return x.replace(F.linear(features, weight, self.bias))

            if x.neighbors is None:
                x.neighbors = neighbor_indices(x.indices)
            padded = torch.cat((features.new_zeros(1, features.shape[1]), features))
            result = features.new_empty(len(features), self.out_channels)
            # Limit the unfolded FP32 buffer to 256 MiB, in multiples of 16 rows.
            rows = (1 << 26) // weight.shape[1] // 16 * 16
            for start in range(0, len(result), rows):
                ids = x.neighbors[start : start + rows]
                block = padded.index_select(0, ids.flatten()).view(len(ids), -1)
                result[start : start + rows] = F.linear(block, weight, self.bias)
                del block
        return x.replace(result)
