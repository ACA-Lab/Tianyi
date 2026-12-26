"""Sparse voxel reductions for the TripoSF mesh decoder."""

import torch


def unique_rows_sorted(rows, return_last=False):
    """sorted row unique + inverse, without aten::unique_dim."""
    if rows.dim() != 2 or rows.shape[1] != 3:
        raise ValueError(f"rows must be [N,3], got {tuple(rows.shape)}")
    n = int(rows.shape[0])
    if n == 0:
        empty = torch.empty(0, dtype=torch.int64, device=rows.device)
        result = (rows.clone(), empty, empty) if return_last else (rows.clone(), empty)
        return result
    original_dtype = rows.dtype
    work = rows.to(torch.int64)
    lo = work.min(dim=0).values
    hi = work.max(dim=0).values
    span = hi - lo
    base = int(span.max().item()) + 1
    if base > (1 << 20):
        unique_cpu, inverse_cpu = torch.unique(
            rows.cpu(), dim=0, sorted=True, return_inverse=True
        )
        last_cpu = torch.full((unique_cpu.shape[0],), -1, dtype=torch.int64)
        last_cpu.scatter_reduce_(
            0,
            inverse_cpu,
            torch.arange(n, dtype=torch.int64),
            reduce="amax",
            include_self=False,
        )
        result = (
            unique_cpu.to(rows.device),
            inverse_cpu.to(rows.device),
            last_cpu.to(rows.device),
        )
        return result if return_last else result[:2]
    shifted = work - lo
    keys = (shifted[:, 0] * base + shifted[:, 1]) * base + shifted[:, 2]
    sorted_keys, order = torch.sort(keys, stable=True)
    is_new = torch.ones(n, dtype=torch.bool, device=rows.device)
    if n > 1:
        is_new[1:] = sorted_keys[1:] != sorted_keys[:-1]
    unique_keys = sorted_keys[is_new]
    ranks = torch.cumsum(is_new.to(torch.int64), dim=0) - 1
    inverse = torch.empty_like(ranks)
    inverse.scatter_(0, order, ranks)
    positions = torch.arange(n, dtype=torch.int64, device=rows.device)
    starts = positions[is_new]
    ends = torch.cat((starts[1:], positions.new_tensor([n])))
    last_original = order.index_select(0, ends - 1)
    x = unique_keys // (base * base)
    y = (unique_keys // base) % base
    z = unique_keys % base
    unique_rows = torch.stack((x + lo[0], y + lo[1], z + lo[2]), dim=1)
    result = (unique_rows.to(original_dtype), inverse, last_original)
    return result if return_last else result[:2]


def get_sparse_attrs(verts, feats, res, sdf_init=True):
    """Equivalent of utils_cube.get_sparse_attrs without unique_dim."""
    if verts.dim() != 2 or verts.shape[1] != 3:
        raise ValueError(f"verts must be [N,3], got {tuple(verts.shape)}")
    unique_verts, _, last_original = unique_rows_sorted(verts, return_last=True)
    feats_sparse = feats.index_select(0, last_original)
    return feats_sparse, unique_verts


def count_index_bounded(index, num_verts, out_dtype):
    """Exact bounded replacement for bincount(index, minlength=num_verts).

    Counts are accumulated with float32 ones via index_add_ (the same dtype
    path already proven by the feature index_add_ on MLU).  Float32 represents
    every integer up to 2**24 exactly; the actual mesh has at most 8 cubes per
    vertex and 101,290,128 corners over 13,580,370 vertices.  Empty bins stay
    zero.  The final cast matches the author's bincount(...).to(value.dtype).
    """
    num_verts = int(num_verts)
    counts = torch.zeros(num_verts, dtype=torch.float32, device=index.device)
    chunk = 1 << 23
    for start in range(0, index.numel(), chunk):
        part = index[start : start + chunk]
        ones = torch.ones(part.shape[0], dtype=torch.float32, device=index.device)
        counts.index_add_(0, part, ones)
    count_max = float(counts.max().item()) if counts.numel() else 0.0
    if count_max > float(1 << 24):
        raise RuntimeError(
            f"count exceeds exact float32 accumulation bound: {count_max}"
        )
    return counts.to(out_dtype)


def cubes_to_verts(num_verts, cubes, value):
    """Equivalent of utils_cube.cubes_to_verts' scatter_reduce(mean)."""
    if cubes.dim() != 2 or cubes.shape[1] != 8:
        raise ValueError(f"cubes must be [V,8], got {tuple(cubes.shape)}")
    if tuple(value.shape[:2]) != tuple(cubes.shape) or value.dim() != 3:
        raise ValueError(f"value must be [V,8,M], got {tuple(value.shape)}")
    num_verts = int(num_verts)
    channels = int(value.shape[2])
    index = cubes.reshape(-1).to(torch.int64)
    source = value.reshape(-1, channels)
    out = torch.zeros((num_verts, channels), dtype=value.dtype, device=value.device)
    out.index_add_(0, index, source)
    counts = count_index_bounded(index, num_verts, value.dtype)
    out.div_(counts.clamp_min(1).unsqueeze(1))
    return out
