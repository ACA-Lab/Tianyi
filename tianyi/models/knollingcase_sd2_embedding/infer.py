"""Generate images with the Knollingcase v4 embedding for Stable Diffusion 2.0."""

from functools import partial
from pathlib import Path

from diffusers import DDIMScheduler

from tianyi.models.sd21_textual_inversion import load_pipeline
from tianyi.models.text_to_image import run_cli


def main():
    run_cli(
        partial(load_pipeline, upcast_vae=True, scheduler_class=DDIMScheduler),
        Path(__file__).with_name("config.json"),
        __doc__,
    )


if __name__ == "__main__":
    main()
