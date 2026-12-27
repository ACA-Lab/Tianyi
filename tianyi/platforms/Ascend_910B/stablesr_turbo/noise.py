"""Reproduce the CPU posterior draw and A100 DDPM noise for StableSR."""

from contextlib import contextmanager
from itertools import count

import torch

from tianyi.platforms.Ascend_910B.noise import normal_block

# The reference initializes the diffusion model after seeding for every image.
# Its uniform and normal initializers advance the CPU generator by this many words.
INIT_DRAWS = 2_392_999_595


def posterior_state(seed):
    generator = torch.Generator().manual_seed(seed)
    buffer = torch.empty(8 * 1024 * 1024)
    for start in range(0, INIT_DRAWS, buffer.numel()):
        buffer[: INIT_DRAWS - start].uniform_(generator=generator)
    return generator.get_state()


@contextmanager
def sampler_noise(seed):
    from ldm.models.diffusion import ddpm

    # q_sample_respace consumes block zero, then the author discards its result.
    blocks = count(1)

    def draw(shape, device, repeat=False):
        return torch.from_numpy(normal_block(seed, shape, next(blocks))).to(device)

    original = ddpm.noise_like
    ddpm.noise_like = draw
    try:
        yield draw
    finally:
        ddpm.noise_like = original
