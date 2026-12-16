"""Run the Linear Red Light LoRA on Stable Diffusion 3.5 Large with MLU590."""

import math
import sys
from pathlib import Path

from tianyi.models.text_to_image import generate_image, run_cli
from tianyi.platforms.MLU_590.cuda_numpy_noise import normal_noise
from tianyi.platforms.MLU_590.sd15_diffusers import prepare_runtime


def load_pipeline(config):
    for module in ("flash_attn", "triton"):
        sys.modules[module] = None
    prepare_runtime()

    import peft.tuners.lora.model as lora_model

    from tianyi.models.sd35_linear_red_light.infer import load_pipeline as load_sd35

    lora_model.is_bnb_available = lambda: False
    lora_model.is_bnb_4bit_available = lambda: False
    return load_sd35(config, device="mlu:0")


def generate(pipe, prompt, *, seed, **sampling):
    import torch

    scale = pipe.vae_scale_factor
    shape = (
        1,
        pipe.transformer.config.in_channels,
        sampling["height"] // scale,
        sampling["width"] // scale,
    )
    noise = normal_noise(seed, 0, math.prod(shape), round_words=True)
    latents = torch.from_numpy(noise).reshape(shape).bfloat16()
    return generate_image(pipe, prompt, seed=seed, latents=latents, **sampling)


if __name__ == "__main__":
    config = (
        Path(__file__).resolve().parents[3] / "models/sd35_linear_red_light/config.json"
    )
    run_cli(
        load_pipeline,
        config,
        __doc__,
        generate=generate,
        sampling_overrides={"generator_device": "mlu:0"},
    )
