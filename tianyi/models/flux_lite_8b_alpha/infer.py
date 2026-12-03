"""Generate an image with FLUX.1 Lite 8B Alpha."""

from pathlib import Path

from tianyi.models.flux_multi_gpu import load_pipeline
from tianyi.models.text_to_image import run_cli

if __name__ == "__main__":
    run_cli(load_pipeline, Path(__file__).with_name("config.json"), __doc__)
