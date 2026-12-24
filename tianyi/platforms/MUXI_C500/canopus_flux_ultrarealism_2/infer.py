"""Generate an image with the Canopus FLUX UltraRealism 2.0 on MetaX C500."""

from pathlib import Path

from tianyi.models.text_to_image import run_cli
from tianyi.platforms.MUXI_C500.flux_lora_offload import load_pipeline

if __name__ == "__main__":
    run_cli(load_pipeline, Path(__file__).with_name("config.json"), __doc__)
