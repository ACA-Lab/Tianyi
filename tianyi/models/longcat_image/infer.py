"""Generate images with LongCat-Image on an A100."""

from functools import partial
from pathlib import Path

from tianyi.models.longcat_image_pipeline import load_pipeline
from tianyi.models.text_to_image import run_cli

if __name__ == "__main__":
    run_cli(
        partial(load_pipeline, device="cuda:0"),
        Path(__file__).with_name("config.json"),
        __doc__,
    )
