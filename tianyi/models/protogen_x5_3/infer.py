"""Generate an image with Protogen x5.3 and DPM-Solver++."""

from functools import partial
from pathlib import Path

import torch
from diffusers import DPMSolverMultistepScheduler

from tianyi.models.stable_diffusion import load_pipeline
from tianyi.models.text_to_image import run_cli


def load(config, *, device):
    pipe = load_pipeline(config, device=device)
    pipe.scheduler = DPMSolverMultistepScheduler.from_config(pipe.scheduler.config)
    return pipe


def main(device="cuda:0"):
    torch.set_num_threads(4)
    run_cli(
        partial(load, device=device), Path(__file__).with_name("config.json"), __doc__
    )


if __name__ == "__main__":
    main()
