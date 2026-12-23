"""Generate images with HassanBlend 1.5.1.2 and the MSE VAE."""

from pathlib import Path

import torch
from diffusers import AutoencoderKL

from tianyi.models.stable_diffusion import load_pipeline as load_sd
from tianyi.models.text_to_image import run_cli

CONFIG = Path(__file__).with_name("config.json")


def load_pipeline(config, *, device="cuda:0"):
    vae = AutoencoderKL.from_pretrained(
        config["vae"]["repo_id"],
        revision=config["vae"]["revision"],
        torch_dtype=torch.float16,
        use_safetensors=True,
    )
    return load_sd(config, device=device, vae=vae)


if __name__ == "__main__":
    run_cli(load_pipeline, CONFIG, __doc__)
