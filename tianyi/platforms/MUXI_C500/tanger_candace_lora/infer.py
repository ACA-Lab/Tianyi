"""Generate images with Tanger's Candace v5 LoRA on MetaX C500."""

from pathlib import Path

from tianyi.models.sd15_modelscope_lora import load_pipeline
from tianyi.models.text_to_image import run_cli

CONFIG = Path(__file__).parents[3] / "models/tanger_candace_lora/config.json"

if __name__ == "__main__":
    run_cli(load_pipeline, CONFIG, __doc__)
