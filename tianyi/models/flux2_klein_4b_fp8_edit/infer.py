"""Edit one original RGB source using the FLUX.2-klein-4b-fp8 weights."""

from pathlib import Path

from tianyi.models.flux2_klein.model import edit
from tianyi.models.flux2_klein_4b_fp8_edit.model import load_pipeline
from tianyi.models.image_to_image import run_cli

if __name__ == "__main__":
    run_cli(load_pipeline, edit, Path(__file__).with_name("config.json"), __doc__)
