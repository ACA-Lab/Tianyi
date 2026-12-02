"""Generate a video with the LTX-Video 0.9.1 Diffusers checkpoint."""

from pathlib import Path

import torch
from diffusers import LTXPipeline

from tianyi.models.video_diffusion import run_cli


def load_pipeline(config):
    return LTXPipeline.from_pretrained(**config["base"], torch_dtype=torch.bfloat16)


if __name__ == "__main__":
    run_cli(load_pipeline, Path(__file__).with_name("config.json"))
