"""Run Anime Kawai Diffusion on a CUDA GPU."""

from functools import partial
from pathlib import Path

from tianyi.models.stable_diffusion import load_pipeline as load_sd_pipeline
from tianyi.models.text_to_image import run_cli

load_pipeline = partial(load_sd_pipeline, upcast_vae=True)


def main():
    run_cli(load_pipeline, Path(__file__).with_name("config.json"), __doc__)


if __name__ == "__main__":
    main()
