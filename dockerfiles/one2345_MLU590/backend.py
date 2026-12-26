"""TorchSparse 1.4 coordinate lookup and voxel operations for SparseNeuS."""

import numpy as np
import torch

_OFFSET = np.uint64(14695981039346656037)
_MULTIPLIER = np.uint64(1099511628211)
_MASK = np.uint64(0x0FFFFFFFFFFFFFFF)


def _coords_numpy(tensor: torch.Tensor) -> np.ndarray:
    return tensor.detach().cpu().numpy().astype(np.int32, copy=False)


def _hash_values(rows: np.ndarray) -> torch.Tensor:
    values = np.full(rows.shape[0], _OFFSET, dtype=np.uint64)
    for column in range(4):
        values ^= rows[:, column].astype(np.uint32).astype(np.uint64)
        values *= _MULTIPLIER
    values = (values >> np.uint64(60)) ^ (values & _MASK)
    return torch.from_numpy(values.astype(np.int64))


def hash_cpu(coords: torch.Tensor) -> torch.Tensor:
    return _hash_values(_coords_numpy(coords))


def kernel_hash_cpu(coords: torch.Tensor, offsets: torch.Tensor) -> torch.Tensor:
    rows = _coords_numpy(coords)
    kernel = offsets.detach().cpu().numpy().astype(np.int32, copy=False)
    hashes = []
    for delta in kernel:
        shifted = rows.copy()
        shifted[:, :3] += delta
        hashes.append(_hash_values(shifted))
    return torch.stack(hashes, dim=0)


def hash_query_cpu(
    queries: torch.Tensor, references: torch.Tensor, reference_indices: torch.Tensor
) -> torch.Tensor:
    query = queries.detach().cpu().numpy().reshape(-1)
    target = references.detach().cpu().numpy().reshape(-1)
    reference = reference_indices.detach().cpu().numpy().reshape(-1)
    order = np.argsort(target, kind="stable")
    sorted_target = target[order]
    positions = np.searchsorted(sorted_target, query, side="left")
    valid = positions < len(sorted_target)
    result = np.zeros(len(query), dtype=np.int64)
    valid_positions = positions[valid]
    matched = sorted_target[valid_positions] == query[valid]
    result[np.flatnonzero(valid)[matched]] = (
        reference[order[valid_positions[matched]]] + 1
    )
    return torch.from_numpy(result)


def count_cpu(indices: torch.Tensor, count: int | torch.Tensor) -> torch.Tensor:
    values = indices.detach().cpu().numpy().reshape(-1).astype(np.int64, copy=False)
    size = int(count)
    result = np.zeros(size, dtype=np.int32)
    valid = values >= 0
    result += np.bincount(values[valid], minlength=size).astype(np.int32)
    return torch.from_numpy(result)


def voxelize_forward_cpu(
    feats: torch.Tensor, indices: torch.Tensor, counts: torch.Tensor
) -> torch.Tensor:
    values = feats.detach().cpu().numpy()
    index = indices.detach().cpu().numpy().reshape(-1).astype(np.int64, copy=False)
    count = counts.detach().cpu().numpy().reshape(-1).astype(np.float32, copy=False)
    result = np.zeros((len(count), values.shape[1]), dtype=np.float32)
    divisor = np.maximum(count[index], 1).astype(np.float32)
    np.add.at(result, index, values.astype(np.float32) / divisor[:, None])
    return torch.from_numpy(result)


def devoxelize_forward_cpu(
    feats: torch.Tensor, indices: torch.Tensor, weights: torch.Tensor
) -> torch.Tensor:
    source = feats.detach().cpu().numpy()
    index = indices.detach().cpu().numpy().astype(np.int64, copy=False)
    weight = weights.detach().cpu().numpy().astype(np.float32, copy=False)
    result = np.zeros((index.shape[0], source.shape[1]), dtype=np.float32)
    for kernel_index in range(8):
        current = index[:, kernel_index]
        valid = current >= 0
        result[valid] += weight[valid, kernel_index, None] * source[current[valid]]
    return torch.from_numpy(result)
