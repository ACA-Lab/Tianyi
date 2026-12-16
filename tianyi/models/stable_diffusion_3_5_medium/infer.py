"""Generate images with Stable Diffusion 3.5 Medium."""

from pathlib import Path

import torch
from diffusers import StableDiffusion3Pipeline
from huggingface_hub import snapshot_download

from tianyi.models.text_to_image import run_cli


def load_pipeline(config, *, device="cuda:0"):
    snapshot = snapshot_download(
        **config["checkpoint"], allow_patterns=config["component_files"]
    )
    pipe = StableDiffusion3Pipeline.from_pretrained(
        snapshot, torch_dtype=torch.bfloat16, local_files_only=True
    )
    return pipe.to(device)


if __name__ == "__main__":
    run_cli(load_pipeline, Path(__file__).with_name("config.json"), __doc__)
