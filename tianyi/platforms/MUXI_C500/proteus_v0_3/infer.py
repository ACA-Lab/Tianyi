"""Generate images with Proteus v0.3 and the author's FP16 VAE."""

from pathlib import Path

from tianyi.models.proteus_v0_2.infer import load_pipeline
from tianyi.models.text_to_image import run_cli

if __name__ == "__main__":
    run_cli(load_pipeline, Path(__file__).with_name("config.json"), __doc__)
