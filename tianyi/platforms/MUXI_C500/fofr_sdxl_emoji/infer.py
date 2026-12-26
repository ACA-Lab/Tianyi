"""Generate images with the fofr SDXL Emoji LoRA on MetaX C500."""

from pathlib import Path

from tianyi.models.text_to_image import run_cli
from tianyi.platforms.MUXI_C500.svenn_sdxl_emoji.infer import load_pipeline

if __name__ == "__main__":
    run_cli(load_pipeline, Path(__file__).with_name("config.json"), __doc__)
