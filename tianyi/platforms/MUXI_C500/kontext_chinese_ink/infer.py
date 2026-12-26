"""Edit photos with the Kontext Chinese Ink LoRA on MetaX C500."""

from pathlib import Path

import peft.tuners.lora.model as lora

from tianyi.models.image_to_image import run_cli
from tianyi.models.kontext_chinese_ink.infer import edit, load_pipeline

CONFIG = Path(__file__).resolve().parents[3] / "models/kontext_chinese_ink/config.json"

if __name__ == "__main__":
    lora.is_bnb_available = lambda: False
    lora.is_bnb_4bit_available = lambda: False
    run_cli(load_pipeline, edit, CONFIG, __doc__)
