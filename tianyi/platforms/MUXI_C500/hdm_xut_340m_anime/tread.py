"""Match CUDA randperm for the 1024 image tokens in each XUT pass."""

import numpy as np
import torch

from tianyi.platforms.MUXI_C500._philox import philox_counters


def permutation(seed, offset, size):
    keys = philox_counters(seed, offset, size)[0] & 0x7FFFFF
    order = np.argsort(keys, kind="stable")
    sorted_keys = keys[order]
    ties = np.flatnonzero(sorted_keys[1:] == sorted_keys[:-1])
    if not ties.size:
        return order

    # CUDA shuffles each run of equal keys with the first lane in the run.
    draws = philox_counters(seed, offset + 4, size)
    end = 0
    for start in ties:
        if start < end:
            continue
        end = np.searchsorted(sorted_keys, sorted_keys[start], side="right")
        for index, pos in enumerate(range(end - 1, start, -1)):
            other = start + int(draws[index][start]) % (pos - start + 1)
            order[pos], order[other] = order[other], order[pos]
    return order


class TreadOrder:
    def __init__(self, seed):
        self.seed = seed
        self.offset = 0

    def __call__(self, size, *, device):
        order = permutation(self.seed, self.offset, size)
        # Each draw consumes four words for sorting and one per token for ties.
        self.offset += 4 + size
        return torch.from_numpy(order).to(device)
