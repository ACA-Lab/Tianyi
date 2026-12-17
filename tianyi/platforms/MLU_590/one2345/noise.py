"""Advance one Philox stream across both Zero123 view stages."""

from itertools import count

import torch

from tianyi.platforms.MLU_590.cuda_numpy_noise import normal_noise

# Each input runs in a fresh process. Every DDIM draw fits one Philox block.
draws = count()


def randn(shape, device, repeat=False):
    size = (1, *shape[1:]) if repeat else shape
    native = torch.randn(size, device=device)
    values = normal_noise(
        torch.initial_seed(), next(draws), native.numel(), round_words=True
    )
    noise = torch.from_numpy(values).reshape(size).to(device)
    return noise.expand(shape) if repeat else noise
