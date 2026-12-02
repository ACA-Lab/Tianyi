"""Run Ligne Claire Anime Diffusion with its single-file SD 1.5 checkpoint."""

from pathlib import Path

from diffusers import DDIMScheduler

from tianyi.models.stable_diffusion import load_single_file
from tianyi.models.text_to_image import run_cli


def load_pipeline(config):
    pipe = load_single_file(config)
    pipe.scheduler = DDIMScheduler.from_config(config["scheduler"])
    return pipe


if __name__ == "__main__":
    run_cli(load_pipeline, Path(__file__).with_name("config.json"), __doc__)
