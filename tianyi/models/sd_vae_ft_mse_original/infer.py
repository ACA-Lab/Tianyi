"""Generate with SD1.5 and Stability AI's fine-tuned MSE VAE."""

from pathlib import Path

from tianyi.models.sd15_vae import load_pipeline
from tianyi.models.text_to_image import run_cli

if __name__ == "__main__":
    run_cli(load_pipeline, Path(__file__).with_name("config.json"), __doc__)
