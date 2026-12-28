"""Generate novel views with Zero-1-to-3 on Ascend 910B."""

from itertools import count

import torch

from tianyi.models.zero123 import infer
from tianyi.platforms.Ascend_910B.device import use_fp32
from tianyi.platforms.Ascend_910B.noise import sfu_noise

DEFAULT_SEED = infer.DEFAULT_SEED
NOMINAL_DISTANCE = infer.NOMINAL_DISTANCE
generate_views = infer.generate_views


def load_model(seed):
    use_fp32()
    model, sampler, sampling = infer.load_model(seed, device="npu:0")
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


if __name__ == "__main__":
    infer.main(loader=load_model)
