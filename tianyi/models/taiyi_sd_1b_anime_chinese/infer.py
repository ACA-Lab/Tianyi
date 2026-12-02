"""Generate images with Taiyi Stable Diffusion 1B Anime Chinese v0.1."""

from pathlib import Path

from tianyi.models.stable_diffusion import load_pipeline
from tianyi.models.text_to_image import run_cli

if __name__ == "__main__":
    run_cli(load_pipeline, Path(__file__).with_name("config.json"), __doc__)
