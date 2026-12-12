"""Generate images with Proteus v0.2 and the FP16 VAE from its model card."""

from pathlib import Path

import torch
from diffusers import AutoencoderKL
from huggingface_hub import snapshot_download

from tianyi.models.stable_diffusion_xl import load_pipeline as load_sdxl
from tianyi.models.text_to_image import run_cli


def load_pipeline(config, *, device="cuda:0"):
    vae_dir = snapshot_download(**config["vae"])
    vae = AutoencoderKL.from_pretrained(
        vae_dir, torch_dtype=torch.float16, local_files_only=True
    )
    return load_sdxl(
        {**config, "load_options": {**config["load_options"], "vae": vae}},
        device=device,
    )


if __name__ == "__main__":
    run_cli(load_pipeline, Path(__file__).with_name("config.json"), __doc__)
