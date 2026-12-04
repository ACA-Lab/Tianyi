"""Generate an image with Anything V3.0 collection checkpoint."""

from pathlib import Path

from tianyi.models.stable_diffusion import load_sd15_single_file
from tianyi.models.text_to_image import run_cli

if __name__ == "__main__":
    run_cli(load_sd15_single_file, Path(__file__).with_name("config.json"), __doc__)
