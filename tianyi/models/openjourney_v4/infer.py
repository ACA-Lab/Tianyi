"""Generate images with Openjourney v4."""

from functools import partial
from pathlib import Path

from tianyi.models.stable_diffusion import load_pipeline
from tianyi.models.text_to_image import run_cli


def main():
    run_cli(
        partial(load_pipeline, upcast_vae=True),
        Path(__file__).with_name("config.json"),
        __doc__,
    )


if __name__ == "__main__":
    main()
