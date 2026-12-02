"""Generate an image conditioned on a lineart conditioning map and control_v11p_sd15_lineart."""

from pathlib import Path

from tianyi.models.image_to_image import run_cli
from tianyi.models.sd15_controlnet.coco import generate, load_pipeline

if __name__ == "__main__":
    run_cli(load_pipeline, generate, Path(__file__).with_name("config.json"), __doc__)
