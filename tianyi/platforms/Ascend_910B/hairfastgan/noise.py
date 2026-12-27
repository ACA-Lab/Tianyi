"""Generate the StyleGAN and SEAN feature noise for one hair transfer."""

import math
from itertools import count

import numpy as np
import torch

from tianyi.platforms.Ascend_910B.noise import normal_block


class FeatureNoise:
    def reset(self, seed):
        self.seed = seed
        self.blocks = count()

    def normal(self, *shape, device, dtype=torch.float32):
        # A 1024 × 1024 map spans two Philox blocks on the A100 grid.
        capacity = 4 * 108 * 2048
        size = math.prod(shape)
        samples = [
            normal_block(self.seed, (min(capacity, size - i),), next(self.blocks))
            for i in range(0, size, capacity)
        ]
        values = np.concatenate(samples).reshape(shape)
        return torch.from_numpy(values).to(device=device, dtype=dtype)


noise = FeatureNoise()
