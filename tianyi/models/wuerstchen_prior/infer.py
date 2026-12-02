"""Generate images with the released Würstchen Prior model."""

from pathlib import Path

from tianyi.models.text_to_image import run_cli
from tianyi.models.wuerstchen_pipeline import load_pipeline

if __name__ == "__main__":
    run_cli(load_pipeline, Path(__file__).with_name("config.json"), __doc__)
