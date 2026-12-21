"""Apply the Technically Color LoRA to Z-Image-Turbo on MetaX C500."""

from pathlib import Path

from tianyi.models.pixel_art_z_image_turbo.infer import load_pipeline
from tianyi.models.text_to_image import run_cli

if __name__ == "__main__":
    run_cli(load_pipeline, Path(__file__).with_name("config.json"), __doc__)
