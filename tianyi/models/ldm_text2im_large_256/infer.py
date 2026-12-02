"""Generate images with the CompVis 256-pixel latent diffusion model."""

from pathlib import Path

import torch
from diffusers import LDMTextToImagePipeline
from huggingface_hub import snapshot_download

from tianyi.models.text_to_image import run_cli


def load_pipeline(config):
    snapshot = snapshot_download(
        **config["checkpoint"], allow_patterns=config["component_files"]
    )
    return LDMTextToImagePipeline.from_pretrained(
        snapshot, torch_dtype=torch.float16, local_files_only=True
    ).to("cuda:0")


if __name__ == "__main__":
    run_cli(load_pipeline, Path(__file__).with_name("config.json"), __doc__)
