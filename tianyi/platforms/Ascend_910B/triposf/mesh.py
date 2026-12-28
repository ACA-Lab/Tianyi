"""Use scalar keys to deduplicate the 1024³ FlexiCubes grid on the host."""

import torch


def _pack(coords, resolution):
    if coords.min() < 0 or coords.max() >= resolution:
        raise ValueError("Voxel coordinate outside the TripoSF extraction grid")
    x, y, z = coords.int().unbind(1)
    return (x * resolution + y) * resolution + z


def voxel_grid(coords, corners):
    side = 1025
    codes = _pack(coords, side)[:, None] + _pack(corners, side)
    keys, inverse = torch.unique(codes.flatten(), sorted=True, return_inverse=True)
    xyz = torch.stack((keys // side**2, keys // side % side, keys % side), dim=1)
    return xyz, inverse.reshape(-1, 8)


def sparse_attrs(coords, feats, resolution, sdf_init):
    keys = _pack(coords, resolution)
    if sdf_init:
        if not torch.all(keys[1:] > keys[:-1]):
            raise ValueError("Expected sorted, unique FlexiCubes vertices")
        return feats, coords

    # Overlapping chunks write to the same cell. Keep the last set of weights.
    values, indices = torch.sort(keys, stable=True)
    keep = torch.ones_like(values, dtype=torch.bool)
    keep[:-1] = values[:-1] != values[1:]
    selected = indices[keep]
    return feats[selected], coords[selected]


def unique_edges_with_counts(edges):
    base = int(edges.max()) + 1
    codes = edges[:, 0].long() * base + edges[:, 1].long()
    keys, inverse, counts = torch.unique(
        codes, sorted=True, return_inverse=True, return_counts=True
    )
    return torch.stack((keys // base, keys % base), dim=1), inverse, counts
