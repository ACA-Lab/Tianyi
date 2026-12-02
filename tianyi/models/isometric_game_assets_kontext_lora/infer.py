"""Edit a source image with Isometric Game Assets Kontext LoRA."""

from pathlib import Path

from tianyi.models.image_to_image import run_cli
from tianyi.models.kontext_dev.kohya import load_kohya_pipeline
from tianyi.models.kontext_dev.model import edit

if __name__ == "__main__":
    run_cli(load_kohya_pipeline, edit, Path(__file__).with_name("config.json"), __doc__)
