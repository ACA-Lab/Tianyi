"""Generate an image with Stable Diffusion 3.5 Medium on MLU590."""

import sys
from pathlib import Path
from unittest.mock import patch

import torch

from tianyi.models.text_to_image import generate_image, run_cli
from tianyi.platforms.MLU_590.a100_noise import normal_noise
from tianyi.platforms.MLU_590.sd15_diffusers import prepare_runtime


def load_pipeline(config):
    sys.modules.update(apex=None, bitsandbytes=None)
    prepare_runtime()
    torch.set_num_threads(4)
    from tianyi.models.stable_diffusion_3_5_medium.infer import (
        load_pipeline as load_sd3,
    )
    from tianyi.platforms.MLU_590.stable_diffusion_3_5_medium.precision import install

    pipe = load_sd3(config, device="mlu:0")
    install(pipe)
    return pipe


def generate(pipe, prompt, *, seed, **sampling):
    from diffusers.pipelines.stable_diffusion_3 import pipeline_stable_diffusion_3

    randn = pipeline_stable_diffusion_3.randn_tensor

    def draw(*args, **kwargs):
        native = randn(*args, **kwargs)
        noise, _ = normal_noise(seed, native.numel())
        return (
            torch.from_numpy(noise).reshape(native.shape).bfloat16().to(native.device)
        )

    with patch.object(pipeline_stable_diffusion_3, "randn_tensor", draw):
        return generate_image(pipe, prompt, seed=seed, **sampling)


if __name__ == "__main__":
    run_cli(
        load_pipeline,
        Path(__file__).resolve().parents[3]
        / "models/stable_diffusion_3_5_medium/config.json",
        __doc__,
        generate=generate,
        sampling_overrides={"generator_device": "mlu:0"},
    )
