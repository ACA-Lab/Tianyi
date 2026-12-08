"""Run SDXL Wrong LoRA with the FP16-corrected VAE."""

from pathlib import Path

import torch
from diffusers import AutoencoderKL
from huggingface_hub import snapshot_download

from tianyi.models.sdxl_lora import load_pipeline as load_sdxl_lora
from tianyi.models.text_to_image import run_cli


def load_pipeline(config, device="cuda:0"):
    vae = AutoencoderKL.from_pretrained(
        snapshot_download(**config["vae"]),
        subfolder="vae",
        variant="fp16",
        torch_dtype=torch.float16,
        local_files_only=True,
        use_safetensors=True,
    )
    return load_sdxl_lora(config, device, vae=vae)


def main():
    run_cli(load_pipeline, Path(__file__).with_name("config.json"), __doc__)


if __name__ == "__main__":
    main()
