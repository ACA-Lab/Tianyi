"""Generate images with the Ghibli Characters FLUX LoRA on MetaX C500."""

from pathlib import Path

from tianyi.models.diffusion_lora import load_pipeline
from tianyi.models.text_to_image import run_cli

if __name__ == "__main__":
    run_cli(load_pipeline, Path(__file__).with_name("config.json"), __doc__)
