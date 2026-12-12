"""Generate images with GuoFeng 3.4."""

from pathlib import Path

from diffusers import DDIMScheduler

from tianyi.models.stable_diffusion import load_sd15_single_file
from tianyi.models.text_to_image import run_cli


def load_pipeline(config):
    return load_sd15_single_file(config, scheduler_class=DDIMScheduler)


if __name__ == "__main__":
    run_cli(load_pipeline, Path(__file__).with_name("config.json"), __doc__)
