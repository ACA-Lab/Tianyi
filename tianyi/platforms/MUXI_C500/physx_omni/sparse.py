"""Build submanifold convolution pairs for overlapping part voxels."""

import itertools
from collections import defaultdict

import torch


def part_pairs(coords, kernel, dilation):
    rows = [tuple(row) for row in coords.tolist()]
    first = {}
    for index, row in enumerate(rows):
        first.setdefault(row, index)

    # Build one half of the kernel and transpose it for the opposite offsets.
    offsets = list(itertools.product(*(range(size) for size in kernel)))
    pairs = [[] for _ in offsets]
    for k, offset in enumerate(offsets[: len(offsets) // 2]):
        delta = tuple(
            (i - size // 2) * d
            for i, size, d in zip(offset, kernel, dilation, strict=True)
        )
        neighbors = defaultdict(list)
        for i, (batch, x, y, z) in enumerate(rows):
            target = first.get((batch, x - delta[0], y - delta[1], z - delta[2]))
            if target is not None:
                neighbors[target].append(i)

        # Each write to a shared voxel needs the previous partial sum.
        for level in range(max(map(len, neighbors.values()), default=0)):
            edges = [
                (indices[level], j)
                for j, indices in neighbors.items()
                if len(indices) > level
            ]
            source, dest = torch.tensor(edges, device=coords.device).T.contiguous()
            pairs[k].append((source, dest))
            pairs[-k - 1].append((dest, source))
    return pairs
