"""Generate images with Z-Image."""

from pathlib import Path

import torch
from diffusers import ZImagePipeline
from huggingface_hub import snapshot_download

from tianyi.models.text_to_image import run_cli


def load_pipeline(config):
    torch.set_num_threads(8)
    source = snapshot_download(**config["checkpoint"])
    pipe = ZImagePipeline.from_pretrained(
        source, torch_dtype=torch.bfloat16, use_safetensors=True, local_files_only=True
    )
    return pipe.to("cuda")


if __name__ == "__main__":
    run_cli(load_pipeline, Path(__file__).with_name("config.json"), __doc__)
