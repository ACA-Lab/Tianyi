"""Generate images with AltDiffusion-m9 and the author's DPM solver."""

from pathlib import Path

from diffusers import DPMSolverMultistepScheduler

from tianyi.models.alt_diffusion_pipeline import load_pipeline as load_alt_diffusion
from tianyi.models.text_to_image import run_cli

CONFIG = Path(__file__).with_name("config.json")


def load_pipeline(config, *, device="cuda:0"):
    pipe = load_alt_diffusion(config, device=device)
    pipe.scheduler = DPMSolverMultistepScheduler.from_config(pipe.scheduler.config)
    return pipe


if __name__ == "__main__":
    run_cli(load_pipeline, CONFIG, __doc__)
