"""Generate images with the Runway Stable Diffusion v1.5 Diffusers snapshot."""

from pathlib import Path

import torch

from tianyi.models.stable_diffusion import load_pipeline
from tianyi.models.text_to_image import run_cli


def load_c500_pipeline(config):
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = True
    return load_pipeline(config)


if __name__ == "__main__":
    run_cli(load_c500_pipeline, Path(__file__).with_name("config.json"), __doc__)
