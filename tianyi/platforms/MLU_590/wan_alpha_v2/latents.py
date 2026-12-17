"""Prepare the Wan-Alpha v2 noise and Gaussian mask."""

import math

import numpy as np
import torch

from tianyi.platforms.MLU_590.a100_noise import normal_noise


def initial_noise(seed, shape, device):
    values, _ = normal_noise(seed, math.prod(shape))
    return torch.from_numpy(values).view(shape).to(device)


def resize_mask(mask, shape):
    # Match CUDA trilinear interpolation. Round after each spatial axis and
    # cast to BF16 only after interpolating along the time axis.
    values = mask.float().cpu().numpy()
    for axis in (2, 1, 0):
        count = shape[axis]
        scale = np.float32(values.shape[axis] / count)
        position = (np.arange(count, dtype=np.float32) + 0.5) * scale - 0.5
        left = position.astype(np.int32)
        weight = (position - left.astype(np.float32)).reshape(
            [count if i == axis else 1 for i in range(3)]
        )
        lower = values.take(left, axis=axis)
        upper = values.take(left + 1, axis=axis)
        values = ((1 - weight).astype(np.float64) * lower + weight * upper).astype(
            np.float32
        )
    return torch.from_numpy(values).bfloat16().unsqueeze(0).to(mask.device)
