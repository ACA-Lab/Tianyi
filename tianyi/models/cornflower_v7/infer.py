"""Generate images with Cornflower v7."""

from pathlib import Path

from diffusers import KDPM2AncestralDiscreteScheduler

from tianyi.models.stable_diffusion import load_single_file
from tianyi.models.text_to_image import run_cli


def load_pipeline(config):
    return load_single_file(config, scheduler_class=KDPM2AncestralDiscreteScheduler)


if __name__ == "__main__":
    run_cli(load_pipeline, Path(__file__).with_name("config.json"), __doc__)
