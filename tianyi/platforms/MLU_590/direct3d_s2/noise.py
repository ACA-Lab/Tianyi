"""Use consecutive A100 Philox offsets for the dense and sparse stages."""

import math

import torch

from tianyi.platforms.MLU_590.a100_noise import normal_noise


def latents_for_stage(shape, dtype, device, generator, mode):
    offset = {"dense": 0, "sparse512": 4}[mode]
    native = torch.randn(shape, dtype=dtype, device=device, generator=generator)
    values, _ = normal_noise(generator.initial_seed(), math.prod(shape), offset)
    return torch.from_numpy(values.astype("<f2")).reshape(shape).to(native)
