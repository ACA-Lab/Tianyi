"""Generate i1's 32-channel latent with the A100 Philox layout."""

import math
from functools import lru_cache

import numpy as np
import torch

from tianyi.platforms.MUXI_C500._philox import philox_counters
from tianyi.platforms.MUXI_C500.pyramid_flow_sd3.noise import fma, radius


@lru_cache
def table(name):
    with np.load("/assets/i1.npz") as tables:
        return tables[name]


def sine(index):
    quadrant = 1 << 23
    position = index % quadrant
    folded = np.where(index & quadrant, quadrant - 1 - position, position)
    value = table("phase")[folded]
    return np.where(index & (2 * quadrant), -value, value)


def initial_noise(seed, shape, device):
    # CUDA draws four normals per thread and writes each lane in a separate pass.
    values = philox_counters(seed, 0, 108 * 2048)
    scale = np.float32(2**-32)
    turn = np.float32(2 * math.pi * scale)
    lanes = []
    for x, y in (values[:2], values[2:]):
        r = np.abs(radius(x.astype(np.float32) * scale + scale / 2))
        angle = fma(y.astype(np.float32), turn, turn / 2)
        cycles = angle.astype(np.float64) * np.float32(1 / (2 * math.pi))
        index = (cycles * (1 << 25)).astype(np.int32)
        index[index >= 1 << 24] &= ~1
        lanes.extend((r * sine(index), r * sine(index + (1 << 23))))
    noise = np.concatenate(lanes)[: math.prod(shape)] + np.float32(0)
    return torch.from_numpy(noise).view(shape).bfloat16().to(device)
