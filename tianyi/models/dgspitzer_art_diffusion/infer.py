"""Generate images with DGSpitzer Art Diffusion."""

from functools import partial
from pathlib import Path

from diffusers import EulerAncestralDiscreteScheduler

from tianyi.models.stable_diffusion import load_pipeline as load_sd
from tianyi.models.text_to_image import run_cli


def load_pipeline(config, *, device):
    pipe = load_sd(config, device=device)
    pipe.scheduler = EulerAncestralDiscreteScheduler.from_config(pipe.scheduler.config)
    return pipe


def main(device="cuda:0"):
    config = Path(__file__).with_name("config.json")
    run_cli(partial(load_pipeline, device=device), config, __doc__)


if __name__ == "__main__":
    main()
