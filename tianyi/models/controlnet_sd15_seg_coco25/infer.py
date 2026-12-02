"""Generate an image with ControlNet 1.1 SD 1.5 Segmentation from a condition map and a caption."""

from pathlib import Path

from tianyi.models.image_to_image import run_cli
from tianyi.models.sd15_controlnet.coco import generate, load_pipeline

if __name__ == "__main__":
    run_cli(load_pipeline, generate, Path(__file__).with_name("config.json"), __doc__)
