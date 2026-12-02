"""Generate with the HLL-5b SD1.x checkpoint."""

from pathlib import Path

import torch
from diffusers import PNDMScheduler

from tianyi.models.stable_diffusion import load_single_file
from tianyi.models.text_to_image import run_cli


def load_pipeline(config):
    torch.set_num_threads(4)
    return load_single_file(config, scheduler_class=PNDMScheduler)


if __name__ == "__main__":
    run_cli(load_pipeline, Path(__file__).with_name("config.json"), __doc__)
