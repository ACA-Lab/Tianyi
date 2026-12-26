"""Generate images with LongCat-Image-Dev on an A100."""

from pathlib import Path

from tianyi.models.longcat_image_pipeline import load_pipeline
from tianyi.models.text_to_image import run_cli


def main():
    run_cli(load_pipeline, Path(__file__).with_name("config.json"), __doc__)


if __name__ == "__main__":
    main()
