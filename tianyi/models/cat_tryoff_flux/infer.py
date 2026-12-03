"""Run the CATVTON-FLUX extract pipeline with its frozen extract checkpoint."""

from functools import partial
from pathlib import Path

from tryoff_inference import run_inference

from tianyi.models.catvton.model import extract, load_pipeline
from tianyi.models.image_to_image import run_cli

if __name__ == "__main__":
    run_cli(
        load_pipeline,
        partial(extract, run_inference),
        Path(__file__).with_name("config.json"),
        __doc__,
        image_count=2,
    )
