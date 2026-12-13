"""Generate images with the HARDblend demo settings."""

from pathlib import Path

from diffusers import DPMSolverMultistepScheduler

from tianyi.models.stable_diffusion import load_pipeline as load_sd_pipeline
from tianyi.models.text_to_image import run_cli


def load_pipeline(config, device="cuda:0"):
    pipe = load_sd_pipeline(config, device=device)
    pipe.scheduler = DPMSolverMultistepScheduler.from_config(pipe.scheduler.config)
    return pipe


if __name__ == "__main__":
    run_cli(load_pipeline, Path(__file__).with_name("config.json"), __doc__)
