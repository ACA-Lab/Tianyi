"""Generate an image with Cool Japan Diffusion and the author's Euler scheduler."""

from functools import partial
from pathlib import Path

from diffusers import EulerDiscreteScheduler

from tianyi.models.stable_diffusion import load_pipeline
from tianyi.models.text_to_image import run_cli


def load(config, *, device):
    pipe = load_pipeline(config, device=device)
    pipe.scheduler = EulerDiscreteScheduler.from_config(pipe.scheduler.config)
    return pipe


def main(device="cuda:0"):
    run_cli(
        partial(load, device=device), Path(__file__).with_name("config.json"), __doc__
    )


if __name__ == "__main__":
    main()
