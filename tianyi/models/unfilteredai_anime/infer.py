"""Generate an image with UnfilteredAI NSFW-GEN Anime."""

from functools import partial
from pathlib import Path

from tianyi.models.stable_diffusion_xl import load_pipeline
from tianyi.models.text_to_image import run_cli

if __name__ == "__main__":
    run_cli(
        partial(load_pipeline, upcast_vae=True),
        Path(__file__).with_name("config.json"),
        __doc__,
    )
