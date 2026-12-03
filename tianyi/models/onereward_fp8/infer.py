"""Fill an image with OneReward FP8."""

from pathlib import Path

from tianyi.models.image_to_image import run_cli
from tianyi.models.onereward_fill import edit, load_pipeline

if __name__ == "__main__":
    run_cli(load_pipeline, edit, Path(__file__).with_name("config.json"), __doc__)
