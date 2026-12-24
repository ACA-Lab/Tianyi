"""Generate an image with the original Stable Diffusion v1.5 components."""

from pathlib import Path

from tianyi.models.stable_diffusion import load_pipeline
from tianyi.models.text_to_image import run_cli

if __name__ == "__main__":
    run_cli(load_pipeline, Path(__file__).with_name("config.json"), __doc__)
