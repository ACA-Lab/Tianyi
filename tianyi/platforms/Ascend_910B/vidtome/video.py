"""Video decoding and token merging for VidToMe."""

import av
import numpy as np
import torch

from tianyi.platforms.Ascend_910B.noise import philox_words


def read_frames(path):
    with av.open(str(path)) as source:
        frames = [frame.to_ndarray(format="rgb24") for frame in source.decode(video=0)]
    return torch.from_numpy(np.stack(frames)).permute(0, 3, 1, 2)


class MergeDraw:
    """VidToMe forks the same CUDA random stream for each attention layer."""

    def __init__(self, device):
        self.device = device
        self.seed = torch.initial_seed()
        self.counter = 0

    def word(self):
        # A scalar CUDA draw consumes one block and uses only the first word.
        first, *_ = philox_words(self.seed, [0], self.counter)
        self.counter += 1
        return int(first[0])

    def randint(self, upper):
        return self.word() % upper

    def rand(self):
        value = np.float32((float(np.float32(self.word())) + 0.5) / 2**32)
        return 0.0 if value == 1 else float(value)
