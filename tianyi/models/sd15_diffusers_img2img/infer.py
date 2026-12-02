"""Image-to-image inference with the original Diffusers SD 1.5 pipeline."""

from pathlib import Path

from tianyi.models.image_to_image import run_cli
from tianyi.models.sd15_img2img import edit, load_pipeline

if __name__ == "__main__":
    run_cli(load_pipeline, edit, Path(__file__).with_name("config.json"), __doc__)
