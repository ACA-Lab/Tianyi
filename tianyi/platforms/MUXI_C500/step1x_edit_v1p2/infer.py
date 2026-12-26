"""Run Step1X-Edit v1.2 on MetaX C500."""

from pathlib import Path

import diffusers
import peft.tuners.lora.model as lora

from tianyi.models.image_to_image import run_cli

if __name__ == "__main__":
    diffusers.utils.import_utils._flash_attn_available = False
    lora.is_bnb_available = lambda: False
    lora.is_bnb_4bit_available = lambda: False

    from tianyi.models.step1x_edit_v1p2 import infer

    run_cli(
        infer.load_pipeline,
        infer.edit,
        Path(infer.__file__).with_name("config.json"),
        __doc__,
    )
