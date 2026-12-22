"""Match the A100 Euler schedule and first latent draw for ColoringBookRedmond."""

import zlib
from functools import wraps
from pathlib import Path

import numpy as np
import torch

from tianyi.platforms.MUXI_C500.pyramid_flow_sd3.noise import normal


def install_scheduler(scheduler):
    path = Path("/assets/euler-sqrt.z")
    offsets = np.frombuffer(zlib.decompress(path.read_bytes()), dtype=np.int8)
    alpha = scheduler.alphas_cumprod.numpy()
    variance = (1 - alpha) / alpha
    # Powers of four have the same rounding pattern for a given mantissa.
    index = (variance.view(np.int32) - (127 << 23)) & 0xFFFFFF
    sigmas = np.sqrt(variance.astype(np.float64)).astype(np.float32)
    sigmas.view(np.int32)[:] += offsets[index]
    original = scheduler.set_timesteps

    @wraps(original)
    def set_timesteps(*args, **kwargs):
        original(*args, **kwargs)
        steps = scheduler.timesteps.cpu().long()
        scheduler.sigmas[:-1].copy_(torch.from_numpy(sigmas)[steps])

    scheduler.set_timesteps = set_timesteps


def install_noise(pipe):
    prepare = pipe.prepare_latents
    scheduler = pipe.scheduler
    scale = scheduler.scale_model_input

    def prepare_latents(
        batch_size,
        num_channels_latents,
        height,
        width,
        dtype,
        device,
        generator,
        latents=None,
    ):
        # Advance the device generator before replacing the first draw.
        original = prepare(
            batch_size,
            num_channels_latents,
            height,
            width,
            dtype,
            device,
            generator,
            latents,
        )
        values = normal(generator.initial_seed(), original.numel())
        noise = torch.from_numpy(values).view_as(original).to(dtype)
        return (noise * scheduler.init_noise_sigma.cpu()).to(device)

    def scale_model_input(sample, timestep):
        scaled = scale(sample, timestep)
        if scheduler.step_index == 0:
            sigma = scheduler.sigmas[0].cpu()
            return (sample.cpu() / (sigma**2 + 1).sqrt()).to(sample.device)
        return scaled

    pipe.prepare_latents = prepare_latents
    scheduler.scale_model_input = scale_model_input
