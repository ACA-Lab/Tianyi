"""Generate Basil Mix portraits with the MSE VAE on MetaX C500."""

from pathlib import Path

import torch
from diffusers import AutoencoderKL
from huggingface_hub import hf_hub_download

from tianyi.models.stable_diffusion import load_pipeline
from tianyi.models.text_to_image import run_cli


def load_model(config):
    vae_config = hf_hub_download(**config["vae_config"])
    vae = AutoencoderKL.from_single_file(
        hf_hub_download(**config["vae"]),
        config=str(Path(vae_config).parent),
        torch_dtype=torch.float16,
        local_files_only=True,
    )
    return load_pipeline(config, vae=vae)


if __name__ == "__main__":
    run_cli(load_model, Path(__file__).with_name("config.json"), __doc__)
