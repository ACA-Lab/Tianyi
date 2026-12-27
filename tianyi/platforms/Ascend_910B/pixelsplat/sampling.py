"""Sample the depth CDF with the thread layout of a 256px A100 forward pass."""

import math

import numpy as np
import torch

from tianyi.platforms.Ascend_910B.noise import philox_pair


def sample(shape, block):
    count = math.prod(shape)
    if count != 2 * 256 * 256 * 3:
        raise ValueError("Expected three depth samples per pixel in two 256px views")
    # One Philox block per thread and scene. The second word fills the tail.
    words = philox_pair(torch.initial_seed(), 108 * 2048, block)
    draws = np.concatenate(words)[:count] * np.float32(2**-32) + np.float32(2**-33)
    draws[draws == 1] = 0
    return torch.from_numpy(draws.reshape(shape))
