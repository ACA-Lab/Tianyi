"""Run Pixel Art XL with the SDXL 0.9 VAE on MetaX C500."""

from functools import partial
from pathlib import Path

from tianyi.models.sdxl_lora import load_pipeline
from tianyi.models.text_to_image import run_cli

if __name__ == "__main__":
    run_cli(
        partial(load_pipeline, add_watermarker=False),
        Path(__file__).with_name("config.json"),
        __doc__,
    )
