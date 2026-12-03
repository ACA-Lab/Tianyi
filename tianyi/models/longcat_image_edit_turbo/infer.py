"""Edit an image with LongCat-Image-Edit-Turbo on an A100."""

from pathlib import Path

from tianyi.models.image_to_image import run_cli
from tianyi.models.longcat_image_pipeline import edit, load_edit_pipeline

if __name__ == "__main__":
    run_cli(load_edit_pipeline, edit, Path(__file__).with_name("config.json"), __doc__)
