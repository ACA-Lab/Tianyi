"""Generate an image with Aurora ONE FP16."""

from functools import partial
from pathlib import Path

from tianyi.models.stable_diffusion import load_sd15_single_file
from tianyi.models.text_to_image import run_cli

if __name__ == "__main__":
    load_pipeline = partial(load_sd15_single_file, upcast_vae=False)
    run_cli(load_pipeline, Path(__file__).with_name("config.json"), __doc__)
