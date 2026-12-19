"""Run Proteus v0.4 with the A100 KDPM2 schedule on one MLU590."""

from math import prod
from pathlib import Path
from unittest.mock import patch

import torch

from tianyi.models.text_to_image import generate_image, run_cli
from tianyi.platforms.MLU_590.a100_noise import normal_noise
from tianyi.platforms.MLU_590.sd15_diffusers import prepare_runtime


def load_pipeline(config):
    prepare_runtime()
    from tianyi.models.stable_diffusion_xl import load_pipeline as load_sdxl
    from tianyi.platforms.MLU_590.proteus_v0_4.schedule import Scheduler

    pipe = load_sdxl(config, device="mlu:0")
    pipe.scheduler = Scheduler.from_config(pipe.scheduler.config)
    return pipe


def generate(pipe, prompt, *, seed, **sampling):
    from diffusers.pipelines.stable_diffusion_xl import pipeline_stable_diffusion_xl
    from diffusers.schedulers import scheduling_k_dpm_2_ancestral_discrete as kdpm

    # The initial latent and 19 ancestral draws share one CUDA generator.
    offset = 0

    def draw(shape, *, device, dtype, **kwargs):
        nonlocal offset
        values, offset = normal_noise(seed, prod(shape), offset)
        # CUDA randn adds the zero mean after the Box-Muller transform.
        values[values == 0] = 0.0
        return torch.from_numpy(values.reshape(shape)).to(device=device, dtype=dtype)

    with (
        patch.object(pipeline_stable_diffusion_xl, "randn_tensor", draw),
        patch.object(kdpm, "randn_tensor", draw),
    ):
        return generate_image(pipe, prompt, seed=seed, **sampling)


if __name__ == "__main__":
    config = Path(__file__).resolve().parents[3] / "models/proteus_v0_4/config.json"
    run_cli(
        load_pipeline,
        config,
        __doc__,
        generate=generate,
        sampling_overrides={"generator_device": "mlu:0"},
    )
