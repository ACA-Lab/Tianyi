"""Generate images with HassanBlend 1.5.1.2 and the MSE VAE on MetaX C500."""

from pathlib import Path

import torch
from diffusers import AutoencoderKL

from tianyi.models.stable_diffusion import load_pipeline as load_sd
from tianyi.models.text_to_image import run_cli


def load_pipeline(config):
    vae = AutoencoderKL.from_pretrained(
        config["vae"]["repo_id"],
        revision=config["vae"]["revision"],
        torch_dtype=torch.float16,
        use_safetensors=True,
    )
    return load_sd(config, vae=vae)


if __name__ == "__main__":
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = True
    run_cli(load_pipeline, Path(__file__).with_name("config.json"), __doc__)
