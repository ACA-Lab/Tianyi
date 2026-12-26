"""TorchSparse 1.4 inference operators for the One-2-3-45 reconstruction grid."""

import numpy as np
import torch

# Each coordinate occupies 14 bits. The last column holds the batch index.
STRIDES = np.array([1, 1 << 14, 1 << 28, 1 << 42], dtype=np.int64)


def hash_cpu(coords):
    return torch.from_numpy(coords.cpu().numpy() @ STRIDES)


def kernel_hash_cpu(coords, offsets):
    shifts = offsets.cpu().numpy() @ STRIDES[:3]
    return hash_cpu(coords)[None, :] + torch.from_numpy(shifts[:, None])


hash_cuda = hash_cpu
kernel_hash_cuda = kernel_hash_cpu


def hash_query_cpu(queries, references, indices):
    keys = references.numpy()
    order = keys.argsort()
    sorted_keys = keys[order]
    query = queries.numpy()
    matches = np.zeros(query.shape, dtype=np.int64)
    # TorchSparse reserves index zero for a missing neighbor.
    for start in range(0, query.size, 250000):
        chunk = query[start : start + 250000]
        index = np.searchsorted(sorted_keys, chunk).clip(max=keys.size - 1)
        matches[start : start + chunk.size] = np.where(
            sorted_keys[index] == chunk, order[index] + 1, 0
        )
    return torch.from_numpy(matches)


def convolution_forward_cuda(inputs, output, weight, neighbor_map, sizes, transposed):
    start = 0
    for kernel, count in enumerate(sizes.tolist()):
        if not count:
            continue
        pairs = neighbor_map[start : start + count].to(
            device=inputs.device, dtype=torch.long
        )
        start += count
        source, target = pairs.unbind(dim=1)
        if transposed:
            source, target = target, source
        output[target] += inputs[source].mm(weight[kernel])
