"""Generate images with the TrinArt CUDA successor and its archived settings."""

from pathlib import Path

from tianyi.models.stable_diffusion import load_pipeline
from tianyi.models.text_to_image import run_cli


def main():
    run_cli(load_pipeline, Path(__file__).with_name("config.json"), __doc__)


if __name__ == "__main__":
    main()
