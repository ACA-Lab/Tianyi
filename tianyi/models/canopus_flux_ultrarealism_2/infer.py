"""Generate an image with the Canopus FLUX UltraRealism 2.0."""

from pathlib import Path

from tianyi.models.flux_lora_offload import load_pipeline
from tianyi.models.text_to_image import run_cli

if __name__ == "__main__":
    run_cli(load_pipeline, Path(__file__).with_name("config.json"), __doc__)
