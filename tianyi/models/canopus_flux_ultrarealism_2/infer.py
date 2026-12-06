"""Generate an image with Canopus FLUX UltraRealism 2.0."""

from pathlib import Path

import torch

from tianyi.models.diffusion_lora import load_offloaded_flux
from tianyi.models.text_to_image import run_cli


def load_pipeline(config):
    torch.set_num_threads(4)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = True
    return load_offloaded_flux(config)


if __name__ == "__main__":
    run_cli(load_pipeline, Path(__file__).with_name("config.json"), __doc__)
