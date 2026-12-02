"""Generate images with Vectorartz Diffusion."""

from pathlib import Path

import torch
from diffusers import EulerAncestralDiscreteScheduler

from tianyi.models.stable_diffusion import load_pipeline as load_stable_diffusion
from tianyi.models.text_to_image import run_cli


def load_pipeline(config):
    torch.set_num_threads(4)
    pipe = load_stable_diffusion(config)
    pipe.scheduler = EulerAncestralDiscreteScheduler.from_config(pipe.scheduler.config)
    return pipe


if __name__ == "__main__":
    run_cli(load_pipeline, Path(__file__).with_name("config.json"), __doc__)
