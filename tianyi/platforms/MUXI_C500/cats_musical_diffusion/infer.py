"""Generate images with Cats Musical Diffusion on MetaX C500."""

from pathlib import Path

import torch
from diffusers import EulerDiscreteScheduler

from tianyi.models.stable_diffusion import load_pipeline as load_sd
from tianyi.models.text_to_image import run_cli


def load_pipeline(config):
    pipe = load_sd(config)
    pipe.scheduler = EulerDiscreteScheduler.from_config(pipe.scheduler.config)
    return pipe


if __name__ == "__main__":
    torch.set_num_threads(4)
    run_cli(load_pipeline, Path(__file__).with_name("config.json"), __doc__)
