"""Generate an image with ShiratakiMix and the archived PNDM sampler."""

from pathlib import Path

from diffusers import PNDMScheduler

from tianyi.models.stable_diffusion import load_pipeline as load_sd_pipeline
from tianyi.models.text_to_image import run_cli


def load_pipeline(config):
    scheduler = PNDMScheduler.from_config(config["scheduler"])
    return load_sd_pipeline(config, scheduler=scheduler)


if __name__ == "__main__":
    run_cli(load_pipeline, Path(__file__).with_name("config.json"), __doc__)
