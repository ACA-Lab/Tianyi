"""Run SDXL with Perturbed Attention Guidance on MLU590."""

import sys
from pathlib import Path

import torch

from tianyi.models.text_to_image import generate_image, run_cli
from tianyi.platforms.MLU_590.a100_noise import normal_noise
from tianyi.platforms.MLU_590.sd15_diffusers import prepare_runtime


def load_pipeline(config):
    sys.modules["mistral_common"] = None
    prepare_runtime()
    from tianyi.models.sdxl_perturbed_attention_guidance.infer import (
        load_pipeline as load_pag,
    )

    return load_pag(config, device="mlu:0")


def generate(pipe, prompt, *, seed, **sampling):
    # SDXL starts from four 128 × 128 latent channels at its native resolution.
    noise, _ = normal_noise(seed, 4 * 128 * 128)
    latents = torch.from_numpy(noise.astype("float16")).reshape(1, 4, 128, 128)
    return generate_image(
        pipe, prompt, seed=seed, latents=latents.to(pipe.device), **sampling
    )


if __name__ == "__main__":
    config = (
        Path(__file__).resolve().parents[3]
        / "models/sdxl_perturbed_attention_guidance/config.json"
    )
    run_cli(
        load_pipeline,
        config,
        __doc__,
        generate=generate,
        sampling_overrides={"generator_device": "mlu:0"},
    )
