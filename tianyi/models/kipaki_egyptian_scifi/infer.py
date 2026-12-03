"""Generate an image using the Kipaki Egyptian Sci-Fi textual-inversion embedding."""

from pathlib import Path

from tianyi.models.sd21_textual_inversion import load_pipeline
from tianyi.models.text_to_image import run_cli

if __name__ == "__main__":
    run_cli(load_pipeline, Path(__file__).with_name("config.json"), __doc__)
