"""Dress a person with separate top and bottom reference photos using FLUX.2 Klein."""

from functools import partial
from pathlib import Path

from tianyi.models.flux2_klein.model import edit_pair, load_pipeline
from tianyi.models.image_to_image import run_cli

if __name__ == "__main__":
    run_cli(
        partial(load_pipeline, sequential=True),
        partial(edit_pair, generator_device="cuda:0"),
        Path(__file__).with_name("config.json"),
        __doc__,
        image_count=3,
    )
