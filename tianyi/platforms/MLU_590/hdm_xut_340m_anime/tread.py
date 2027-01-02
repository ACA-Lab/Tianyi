"""CUDA-compatible token selection for HDM XUT on MLU590."""

import numpy as np
import torch

from tianyi.platforms.MLU_590.cuda_numpy_noise import philox_words


class TreadStream:
    """Route only XUT's 1024-token randperm through the CUDA key ordering."""

    def __init__(self, seed):
        self.seed = seed
        self.counter = 0

    def __getattr__(self, name):
        return getattr(torch, name)

    def randperm(self, size, *, device):
        if size != 1024 or torch.device(device).type != "mlu":
            return torch.randperm(size, device=device)
        # CUDA uses 23 low bits per key at this length, then resolves
        # equal-key runs with a second Philox launch.
        keys = philox_words(self.seed, self.counter, size)[0] & 0x7FFFFF
        order = np.argsort(keys, kind="stable")
        sorted_keys = keys[order]
        ties = np.flatnonzero(sorted_keys[1:] == sorted_keys[:-1])
        if ties.size:
            words = philox_words(self.seed, self.counter + 1, size)
            end = 0
            for start in ties:
                if start < end:
                    continue
                end = np.searchsorted(sorted_keys, sorted_keys[start], side="right")
                for draw, pos in enumerate(range(end - 1, start, -1)):
                    if draw and draw % 4 == 0:
                        words = philox_words(
                            self.seed, self.counter + 1 + draw // 4, size
                        )
                    other = start + int(words[draw % 4][start]) % (pos - start + 1)
                    order[pos], order[other] = order[other], order[pos]
        # One four-word block for keys plus 1024 words reserved for ties.
        self.counter += 1 + size // 4
        return torch.from_numpy(order).to(device)
