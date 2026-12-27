"""Match the two FLUX ControlNet noise draws to the A100 seed."""

from contextlib import contextmanager
from functools import partial
from unittest.mock import patch

import torch
from diffusers.models.autoencoders import vae
from diffusers.pipelines.flux import pipeline_flux_controlnet

from tianyi.platforms.Ascend_910B.noise import normal_block


def draw(shape, *, generator, device, dtype, counter):
    seed = generator.initial_seed() if generator is not None else torch.initial_seed()
    values = normal_block(seed, shape, counter, fused_angle=True)
    return torch.from_numpy(values).to(dtype).to(device)


@contextmanager
def control_noise():
    # The VAE samples the condition before the pipeline draws the initial latent.
    with (
        patch.object(vae, "randn_tensor", partial(draw, counter=0)),
        patch.object(
            pipeline_flux_controlnet, "randn_tensor", partial(draw, counter=1)
        ),
    ):
        yield
