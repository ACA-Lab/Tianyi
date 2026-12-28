from itertools import count

import torch

from tianyi.platforms.Ascend_910B.device import use_fp32
from tianyi.platforms.Ascend_910B.noise import sfu_noise


def load_ddim(loader, seed):
    use_fp32()
    model, sampler, sampling = loader(seed, device="npu:0")
    generator = torch.Generator().manual_seed(seed)
    offsets = count()

    # The GSO run uses one random stream for all objects and camera angles.
    def noise_like(shape, device, repeat=False):
        noise = sfu_noise(
            (1, *shape[1:]) if repeat else shape,
            generator=generator,
            device=device,
            dtype=torch.float32,
            counter=next(offsets),
        )
        return noise.expand(shape) if repeat else noise

    sampler.noise_like = noise_like
    return model, sampler, sampling
