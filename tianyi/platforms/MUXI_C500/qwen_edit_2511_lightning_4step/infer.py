"""Run Qwen Image Edit 2511 Lightning (4 steps) on MetaX C500."""

from pathlib import Path

import peft.tuners.lora.model as lora

from tianyi.models.image_to_image import run_cli
from tianyi.models.qwen_edit_2511_lightning_4step import infer

if __name__ == "__main__":
    lora.is_bnb_available = lambda: False
    lora.is_bnb_4bit_available = lambda: False
    run_cli(
        infer.load_pipeline,
        infer.edit,
        Path(infer.__file__).with_name("config.json"),
        __doc__,
    )
