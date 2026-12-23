"""Run Cats Musical Diffusion on a CUDA GPU."""

from pathlib import Path

import torch
from diffusers import EulerDiscreteScheduler

from tianyi.models.stable_diffusion import load_pipeline as load_sd
from tianyi.models.text_to_image import run_cli


def load_pipeline(config, device="cuda:0"):
    pipe = load_sd(config, device=device)
    pipe.scheduler = EulerDiscreteScheduler.from_config(pipe.scheduler.config)
    return pipe


def main():
    torch.set_num_threads(4)
    run_cli(load_pipeline, Path(__file__).with_name("config.json"), __doc__)


if __name__ == "__main__":
    main()
