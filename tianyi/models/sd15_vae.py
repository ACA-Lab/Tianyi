"""Build the SD1.5 pipeline used to benchmark the original fine-tuned VAEs."""

from pathlib import Path

import torch
from diffusers import AutoencoderKL, PNDMScheduler, UniPCMultistepScheduler
from huggingface_hub import hf_hub_download

from tianyi.models.stable_diffusion import load_single_file


def load_pipeline(config, device="cuda:0"):
    vae_config = hf_hub_download(**config["vae_config"])
    vae = AutoencoderKL.from_single_file(
        hf_hub_download(**config["vae"]),
        config=str(Path(vae_config).parent),
        torch_dtype=torch.float16,
        local_files_only=True,
    )
    scheduler_config = hf_hub_download(**config["base_scheduler"])
    original = PNDMScheduler.from_pretrained(
        Path(scheduler_config).parent, local_files_only=True
    )
    scheduler = UniPCMultistepScheduler.from_config(original.config)
    return load_single_file(config, device=device, vae=vae, scheduler=scheduler)
