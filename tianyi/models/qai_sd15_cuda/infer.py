"""Generate images with the CUDA SD 1.5 checkpoint used for M001624."""

from pathlib import Path

import torch
from diffusers import StableDiffusionPipeline

from tianyi.models.modelscope_files import download_files
from tianyi.models.text_to_image import run_cli


def load_pipeline(config, *, device="cuda:0"):
    checkpoint = download_files(**config["checkpoint"])
    return StableDiffusionPipeline.from_pretrained(
        checkpoint,
        torch_dtype=torch.float16,
        use_safetensors=True,
        safety_checker=None,
        local_files_only=True,
    ).to(device)


if __name__ == "__main__":
    run_cli(load_pipeline, Path(__file__).with_name("config.json"), __doc__)
