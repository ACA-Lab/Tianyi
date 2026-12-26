"""Generate a Hitokomoru Diffusion v2 image with DPM-Solver++."""

from pathlib import Path

import torch
from diffusers import DPMSolverMultistepScheduler

from tianyi.models.stable_diffusion import load_pipeline as load_sd_pipeline
from tianyi.models.text_to_image import generate_image, run_cli


def load_pipeline(config, device="cuda:0"):
    pipe = load_sd_pipeline(config, device=device)
    pipe.scheduler = DPMSolverMultistepScheduler.from_config(pipe.scheduler.config)
    return pipe


def generate(pipe, prompt, **sampling):
    with torch.autocast("cuda", dtype=torch.float16):
        return generate_image(pipe, prompt, **sampling)


if __name__ == "__main__":
    run_cli(
        load_pipeline,
        Path(__file__).with_name("config.json"),
        __doc__,
        generate=generate,
    )
