"""Sparse voxel lookups for the TRELLIS.2 geometry decoder."""

import torch

# the kernel's 0xffffffff miss marker lands in caller code as int32(-1)
# after the official `.int()` cast (torch wraps the 0xffffffff scalar the
# same way on comparison), so -1 is the exact equivalent sentinel here
_MISS = -1


def _linear_keys(coords_bxyz: torch.Tensor) -> torch.Tensor:
    c = coords_bxyz.to(torch.int64)
    # coords live in [0, 1023] per SparseTensor contract (batch col first)
    return ((c[:, 0] * 1024 + c[:, 1]) * 1024 + c[:, 2]) * 1024 + c[:, 3]


def hashmap_insert_3d_idx_as_val_cuda(
    hashmap_keys: torch.Tensor,
    hashmap_vals: torch.Tensor,
    coords: torch.Tensor,
    gx: int,
    gy: int,
    gz: int,
) -> None:
    if coords.shape[0] == 0:
        lin = torch.empty(0, dtype=torch.int64, device=coords.device)
        order = lin.clone()
    else:
        lin = _linear_keys(coords)
        order = torch.argsort(lin)
    hashmap_keys._puretorch_sorted = lin[order] if coords.shape[0] else lin
    hashmap_keys._puretorch_order = order


def hashmap_lookup_3d_cuda(
    hashmap_keys: torch.Tensor,
    hashmap_vals: torch.Tensor,
    queries: torch.Tensor,
    gx: int,
    gy: int,
    gz: int,
) -> torch.Tensor:
    out = torch.full(
        (queries.shape[0],), _MISS, dtype=torch.int32, device=queries.device
    )
    if queries.shape[0] == 0 or not hasattr(hashmap_keys, "_puretorch_sorted"):
        return out
    sorted_keys = hashmap_keys._puretorch_sorted
    order = hashmap_keys._puretorch_order
    q = _linear_keys(queries)
    pos = torch.searchsorted(sorted_keys, q)
    pos_c = pos.clamp(max=max(sorted_keys.shape[0] - 1, 0))
    hit = sorted_keys[pos_c] == q
    idx = order[pos_c].to(torch.int64)
    out[hit] = idx[hit].to(torch.int32)
    return out
