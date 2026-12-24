"""Generate an image with the FLUX Ton618 Only Stickers LoRA."""

from pathlib import Path

from tianyi.models.text_to_image import run_cli
from tianyi.platforms.MUXI_C500.flux_lora_offload import load_pipeline

if __name__ == "__main__":
    run_cli(load_pipeline, Path(__file__).with_name("config.json"), __doc__)
