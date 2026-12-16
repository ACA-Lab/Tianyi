"""Prepare the first DMD2 latent for distilled Wan videos on MLU590."""

import math

import torch

from tianyi.platforms.MLU_590.a100_noise import normal_noise
from tianyi.platforms.MLU_590.precision import set_precision


def prepare_latents(self, seed, latent_shape, dtype=torch.float32):
    # This DMD2 scheduler draws noise only once, before the first step.
    from lightx2v.models.schedulers.wan.scheduler import WanScheduler

    WanScheduler.prepare_latents(self, seed, latent_shape, dtype)
    noise, _ = normal_noise(seed, math.prod(latent_shape))
    self.latents = torch.from_numpy(noise).reshape(latent_shape).to("mlu", dtype)


def prepare_runtime():
    set_precision()
    from lightx2v.models.schedulers.wan.step_distill.scheduler import (
        WanStepDistillScheduler,
    )

    WanStepDistillScheduler.prepare_latents = prepare_latents
