"""Extract TripoSG surfaces on the CPU with DISO 0.1.4's dual marching cubes tables."""

import re
from functools import lru_cache
from pathlib import Path

import numpy as np
import torch


@lru_cache
def load_tables():
    source = Path("/opt/tianyi/actionmesh/cudualmc.cu").read_text()
    source = re.sub(r"/\*.*?\*/|//[^\n]*", "", source, flags=re.S)
    tables = {}
    for name, shape in {
        "mcEdgeLocations": (12, 4),
        "mcFirstPatchIndex": (257,),
        "mcFirstEdgeIndex": (359,),
        "mcEdgeIndex": (1536,),
        "problematicConfigs": (256,),
        "dmcEdgeOffset": (256, 12),
        "dmcQuad": (6, 4, 4),
    }.items():
        data = re.search(
            rf"\b{name}\s*(?:\[[^\]]+\])+\s*=\s*\{{(.*?)\}}\s*;", source, re.S
        )
        tables[name] = np.array(re.findall(r"-?\d+", data[1]), dtype=np.int64).reshape(
            shape
        )
    return tables


def cell_codes(grid, level):
    # Limit temporary storage to eight x slices of the dense TripoSG grid.
    cells = []
    values = []
    nx, ny, nz = np.subtract(grid.shape, 1)
    for x in range(0, nx, 8):
        width = min(8, nx - x)
        signs = grid[x : x + width + 1] >= level
        codes = np.zeros((width, ny, nz), dtype=np.uint8)
        for bit in range(8):
            i, j, k = bit & 1, bit >> 1 & 1, bit >> 2
            codes |= (
                signs[i : i + width, j : j + ny, k : k + nz].astype(np.uint8) << bit
            )
        loc = np.nonzero((codes != 0) & (codes != 255))
        cells.append(np.column_stack((loc[0] + x, loc[1], loc[2])))
        values.append(codes[loc])
    return np.concatenate(cells), np.concatenate(values)


def resolve_ambiguities(cells, codes, strides, tables):
    flat = cells @ strides
    direction = tables["problematicConfigs"][codes]
    selected = np.flatnonzero(direction != 255)
    axis = direction[selected] // 2
    delta = (direction[selected] % 2 * 2 - 1) * strides[axis]
    neighbor = flat[selected] + delta
    index = np.searchsorted(flat, neighbor).clip(max=len(flat) - 1)
    flip = (flat[index] == neighbor) & (direction[index] != 255)
    codes[selected[flip]] ^= 255
    return flat


def expand_ranges(start, count):
    owner = np.repeat(np.arange(len(start)), count)
    first = count.cumsum() - count
    return owner, start[owner] + np.arange(len(owner)) - first[owner]


def vertices(grid, level, cells, codes, tables, normalize):
    patches = tables["mcFirstPatchIndex"]
    first = patches[codes]
    counts = patches[codes + 1] - first
    cell, patch = expand_ranges(first, counts)
    edges = tables["mcFirstEdgeIndex"]
    start = edges[patch]
    lengths = edges[patch + 1] - start
    owner, edge = expand_ranges(start, lengths)
    locations = tables["mcEdgeLocations"][tables["mcEdgeIndex"][edge]]
    a = cells[cell[owner]] + locations[:, :3]
    b = a + (locations[:, 3, None] == np.arange(3))
    low, high = grid[tuple(a.T)], grid[tuple(b.T)]
    t = np.full_like(low, 0.5)
    np.divide(level - low, high - low, out=t, where=low != high)
    points = a.astype(np.float32) + (b - a).astype(np.float32) * t.clip(0, 1)[:, None]
    # Accumulate intersections in table order to preserve FP32 rounding.
    result = np.zeros((len(patch), 3), dtype=np.float32)
    np.add.at(result, owner, points)
    result *= (1.0 / lengths).astype(np.float32)[:, None]
    result -= 1
    if normalize:
        result /= np.array(grid.shape, dtype=np.float32) - 3
    return result, counts.cumsum() - counts


def quads(grid, level, codes, flat, strides, first, tables):
    signs = grid.ravel()[flat] >= level
    adjacent = grid.ravel()[flat[:, None] + strides] >= level
    owner, axis = np.nonzero(signs[:, None] != adjacent)
    rules = tables["dmcQuad"][axis + 3 * signs[owner]]
    neighbors = flat[owner, None] + rules[:, :, :3] @ strides
    index = np.searchsorted(flat, neighbors)
    offsets = tables["dmcEdgeOffset"][codes[index], rules[:, :, 3]]
    if (offsets < 0).any() or not np.array_equal(flat[index], neighbors):
        raise ValueError("Invalid dual marching cubes neighborhood")
    return (first[index] + offsets).astype(np.int32)


def triangulate(points, faces):
    def unit(v):
        return v / np.maximum(np.sqrt((v**2).sum(axis=-1, keepdims=True)), 1e-12)

    def max_cosine(indices):
        a, b, c = [points[faces[:, i]] for i in indices]
        angles = [
            (unit(y - x) * unit(z - x)).sum(axis=-1)
            for x, y, z in ((a, b, c), (b, c, a), (c, a, b))
        ]
        return np.maximum.reduce(angles)

    left = np.maximum(max_cosine((0, 1, 3)), max_cosine((1, 2, 3)))
    right = np.maximum(max_cosine((0, 1, 2)), max_cosine((0, 2, 3)))
    mask = left < right
    a = faces[mask][:, [0, 1, 3, 1, 2, 3]]
    b = faces[~mask][:, [0, 1, 2, 0, 2, 3]]
    return np.concatenate((a, b)).reshape(-1, 3).astype(np.int64)


class DiffDMC(torch.nn.Module):
    def __init__(self, dtype=torch.float32):
        super().__init__()
        if dtype != torch.float32:
            raise ValueError("TripoSG requires a float32 density grid")

    def forward(
        self, grid, deform=None, isovalue=0.0, return_quads=False, normalize=True
    ):
        if deform is not None or grid.ndim != 3 or grid.dtype != torch.float32:
            raise ValueError("Expected an undeformed 3D float32 grid")
        data = grid.detach().cpu().contiguous().numpy()
        level = np.float32(isovalue)
        if data.min() >= level or data.max() <= level:
            return grid.new_empty((0, 3)), grid.new_empty((0, 4), dtype=torch.int32)
        tables = load_tables()
        padded = np.pad(data, 1, constant_values=level + 1)
        strides = np.array(padded.strides) // padded.itemsize
        cells, codes = cell_codes(padded, level)
        codes = codes.astype(np.int64)
        flat = resolve_ambiguities(cells, codes, strides, tables)
        points, first = vertices(padded, level, cells, codes, tables, normalize)
        faces = quads(padded, level, codes, flat, strides, first, tables)
        if not return_quads:
            faces = triangulate(points, faces)
        return torch.from_numpy(points).to(grid.device), torch.from_numpy(faces).to(
            grid.device
        )
