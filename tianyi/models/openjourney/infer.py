"""Generate images with Openjourney."""

from pathlib import Path

import torch

from tianyi.models.stable_diffusion import load_pipeline as load_sd
from tianyi.models.text_to_image import run_cli


def load_pipeline(config, device="cuda:0"):
    return load_sd(config, device=device).to(dtype=torch.float16)


if __name__ == "__main__":
    run_cli(load_pipeline, Path(__file__).with_name("config.json"), __doc__)
