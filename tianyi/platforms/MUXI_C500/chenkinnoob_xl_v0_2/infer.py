"""Generate images with ChenkinNoob XL v0.2 and Euler ancestral on MetaX C500."""

from pathlib import Path

from tianyi.models.stable_diffusion_xl import load_pipeline
from tianyi.models.text_to_image import run_cli

if __name__ == "__main__":
    run_cli(load_pipeline, Path(__file__).with_name("config.json"), __doc__)
