"""Generate an image with FLUX.1 Lite 8B in BF16."""

from pathlib import Path

from tianyi.models.flux_checkpoint import load_pipeline
from tianyi.models.text_to_image import run_cli

if __name__ == "__main__":
    run_cli(load_pipeline, Path(__file__).with_name("config.json"), __doc__)
