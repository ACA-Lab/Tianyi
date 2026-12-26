"""Generate an image with AiArtLab's pinned SDXS pipeline."""

from pathlib import Path

import torch
from diffusers import DiffusionPipeline
from huggingface_hub import snapshot_download

from tianyi.models.text_to_image import run_cli


def load_pipeline(config, *, device="cuda:0"):
    checkpoint = snapshot_download(
        **config["checkpoint"], allow_patterns=config["component_files"]
    )
    return DiffusionPipeline.from_pretrained(
        checkpoint,
        torch_dtype=torch.float16,
        trust_remote_code=True,
        local_files_only=True,
    ).to(device)


if __name__ == "__main__":
    run_cli(load_pipeline, Path(__file__).with_name("config.json"), __doc__)
