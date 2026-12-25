"""Run fofr SDXL Emoji on a CUDA GPU."""

from pathlib import Path

from tianyi.models.svenn_sdxl_emoji.infer import load_pipeline
from tianyi.models.text_to_image import run_cli

if __name__ == "__main__":
    run_cli(load_pipeline, Path(__file__).with_name("config.json"), __doc__)
