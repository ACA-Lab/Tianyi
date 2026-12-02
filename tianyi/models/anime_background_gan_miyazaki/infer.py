"""Apply the fixed Miyazaki CartoonGAN style to an input photo."""

from pathlib import Path

from tianyi.models.cartoongan.model import edit, load_pipeline
from tianyi.models.image_to_image import run_cli

if __name__ == "__main__":
    run_cli(load_pipeline, edit, Path(__file__).with_name("config.json"), __doc__)
