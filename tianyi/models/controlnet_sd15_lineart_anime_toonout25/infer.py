"""Generate an image from a conditioning map using lllyasviel/control_v11p_sd15s2_lineart_anime."""

from pathlib import Path

from tianyi.models.image_to_image import run_cli
from tianyi.models.sd15_controlnet.coco import generate, load_pipeline

if __name__ == "__main__":
    run_cli(load_pipeline, generate, Path(__file__).with_name("config.json"), __doc__)
