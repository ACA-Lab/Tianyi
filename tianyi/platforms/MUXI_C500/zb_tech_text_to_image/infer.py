"""Generate images with the ZB-Tech SDXL LoRA on MetaX C500."""

from pathlib import Path

from tianyi.models.text_to_image import run_cli
from tianyi.models.zb_tech_text_to_image import infer

if __name__ == "__main__":
    run_cli(infer.load_pipeline, Path(infer.__file__).with_name("config.json"), __doc__)
