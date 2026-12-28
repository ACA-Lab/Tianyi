"""Keep the two Zero123++ random streams independent."""

from contextlib import contextmanager
from itertools import count
from unittest.mock import patch

import torch
from diffusers.pipelines.stable_diffusion import pipeline_stable_diffusion
from diffusers.schedulers import scheduling_euler_ancestral_discrete

from .noise import sfu_noise


def device_stream(seed):
    generator = torch.Generator().manual_seed(seed)
    draws = count()

    def draw(shape, *, device, dtype, **kwargs):
        return sfu_noise(
            shape, generator=generator, counter=next(draws), device=device, dtype=dtype
        )

    return draw


@contextmanager
def view_noise(vae, seed, sample):
    # VAE sampling and reference noise share the global device RNG.
    condition = device_stream(seed)

    def like(latent):
        return condition(latent.shape, device=latent.device, dtype=latent.dtype)

    with (
        patch.object(vae, "randn_tensor", condition),
        patch.object(torch, "randn_like", like),
        patch.object(pipeline_stable_diffusion, "randn_tensor", sample),
        patch.object(scheduling_euler_ancestral_discrete, "randn_tensor", sample),
    ):
        yield
