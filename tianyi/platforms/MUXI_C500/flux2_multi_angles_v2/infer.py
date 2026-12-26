"""Run FLUX.2 Multi-Angles LoRA v2 on MetaX C500."""

from pathlib import Path

import peft.tuners.lora.model as lora

from tianyi.models.flux2_multi_angles_v2 import infer
from tianyi.models.image_to_image import run_cli

if __name__ == "__main__":
    lora.is_bnb_available = lambda: False
    lora.is_bnb_4bit_available = lambda: False
    run_cli(
        infer.load_pipeline,
        infer.edit,
        Path(infer.__file__).with_name("config.json"),
        __doc__,
    )
