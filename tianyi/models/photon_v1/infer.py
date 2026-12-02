"""Run Photon v1 with its single-file SD 1.5 checkpoint."""

from functools import partial
from pathlib import Path

from diffusers import EulerDiscreteScheduler

from tianyi.models.stable_diffusion import load_single_file
from tianyi.models.text_to_image import run_cli

load_pipeline = partial(load_single_file, scheduler_class=EulerDiscreteScheduler)


if __name__ == "__main__":
    run_cli(load_pipeline, Path(__file__).with_name("config.json"), __doc__)
