"""Generate images with the BizGen SPO checkpoint."""

from pathlib import Path

import torch
from diffusers import StableDiffusionXLPipeline
from huggingface_hub import snapshot_download

from tianyi.models.text_to_image import run_cli


def load_pipeline(config):
    checkpoint = Path(snapshot_download(**config["checkpoint"])) / "spo"
    return StableDiffusionXLPipeline.from_pretrained(
        checkpoint, torch_dtype=torch.float16, use_safetensors=True
    ).to("cuda:0")


if __name__ == "__main__":
    run_cli(load_pipeline, Path(__file__).with_name("config.json"), __doc__)
