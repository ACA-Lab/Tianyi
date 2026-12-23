"""Run the Proteus v0.3 Diffusers example on A100."""

from pathlib import Path

from tianyi.models.proteus_v0_2.infer import load_pipeline
from tianyi.models.text_to_image import run_cli

if __name__ == "__main__":
    run_cli(load_pipeline, Path(__file__).with_name("config.json"), __doc__)
