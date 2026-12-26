"""Run Haru no Sumi on a CUDA GPU."""

from functools import partial
from pathlib import Path

from diffusers import PNDMScheduler

from tianyi.models.stable_diffusion import load_single_file
from tianyi.models.text_to_image import generate_image as generate_image
from tianyi.models.text_to_image import run_cli

load_pipeline = partial(load_single_file, scheduler_class=PNDMScheduler)


def main():
    run_cli(load_pipeline, Path(__file__).with_name("config.json"), __doc__)


if __name__ == "__main__":
    main()
