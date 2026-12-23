"""Generate Basil Mix images with the recommended Stability AI MSE VAE."""

from functools import partial
from pathlib import Path

import torch
from diffusers import AutoencoderKL
from huggingface_hub import hf_hub_download

from tianyi.models.stable_diffusion import load_pipeline
from tianyi.models.text_to_image import run_cli


def load_model(config, *, device):
    vae_config = hf_hub_download(**config["vae_config"])
    vae = AutoencoderKL.from_single_file(
        hf_hub_download(**config["vae"]),
        config=str(Path(vae_config).parent),
        torch_dtype=torch.float16,
        local_files_only=True,
    )
    return load_pipeline(config, device=device, vae=vae)


def main(device="cuda:0"):
    config = Path(__file__).with_name("config.json")
    run_cli(partial(load_model, device=device), config, __doc__)


if __name__ == "__main__":
    main()
