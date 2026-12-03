"""Generate an image from a depth map and a caption with FLUX.1 Depth [dev]."""

from pathlib import Path

from tianyi.models.flux_control import generate, load_pipeline
from tianyi.models.image_to_image import run_cli

if __name__ == "__main__":
    run_cli(load_pipeline, generate, Path(__file__).with_name("config.json"), __doc__)
