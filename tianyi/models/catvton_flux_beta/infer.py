"""Run the CATVTON-FLUX tryon pipeline with its frozen tryon checkpoint."""

from functools import partial
from pathlib import Path

from tryon_inference import run_inference

from tianyi.models.catvton.model import load_pipeline, try_on
from tianyi.models.image_to_image import run_cli

if __name__ == "__main__":
    run_cli(
        load_pipeline,
        partial(try_on, run_inference),
        Path(__file__).with_name("config.json"),
        __doc__,
        image_count=3,
    )
