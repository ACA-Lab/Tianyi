"""Generate images with PixArt-LCM-XL/2 1024 MS."""

from functools import partial
from pathlib import Path

from diffusers import LCMScheduler, PixArtAlphaPipeline

from tianyi.models.pixart import load_pipeline
from tianyi.models.text_to_image import run_cli

if __name__ == "__main__":
    run_cli(
        partial(
            load_pipeline,
            pipeline_class=PixArtAlphaPipeline,
            scheduler_class=LCMScheduler,
        ),
        Path(__file__).with_name("config.json"),
        __doc__,
    )
