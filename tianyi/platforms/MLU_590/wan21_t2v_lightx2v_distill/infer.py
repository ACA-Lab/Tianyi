"""Generate a four-step Wan2.1 video with LightX2V on MLU590."""

import math
from pathlib import Path

import torch

from tianyi.platforms.MLU_590.a100_noise import normal_noise
from tianyi.platforms.MLU_590.precision import set_precision


def prepare_latents(self, seed, latent_shape, dtype=torch.float32):
    # This DMD2 scheduler draws noise only once, before the first step.
    from lightx2v.models.schedulers.wan.scheduler import WanScheduler

    WanScheduler.prepare_latents(self, seed, latent_shape, dtype)
    noise, _ = normal_noise(seed, math.prod(latent_shape))
    self.latents = torch.from_numpy(noise).reshape(latent_shape).to("mlu", dtype)


def main():
    set_precision()
    from lightx2v.models.schedulers.wan.step_distill.scheduler import (
        WanStepDistillScheduler,
    )

    from tianyi.models.wan_distilled_lightx2v import generate

    WanStepDistillScheduler.prepare_latents = prepare_latents
    models = Path(__file__).resolve().parents[3] / "models"
    generate(models / "wan21_t2v_lightx2v_distill/config.json")


if __name__ == "__main__":
    main()
