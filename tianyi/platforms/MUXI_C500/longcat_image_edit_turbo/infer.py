"""Edit an image with LongCat-Image-Edit-Turbo on MetaX C500."""

from pathlib import Path

import peft.tuners.lora.model as lora

from tianyi.models.image_to_image import run_cli
from tianyi.models.longcat_image_edit_turbo import infer

if __name__ == "__main__":
    lora.is_bnb_available = lambda: False
    lora.is_bnb_4bit_available = lambda: False
    run_cli(
        infer.load_edit_pipeline,
        infer.edit,
        Path(infer.__file__).with_name("config.json"),
        __doc__,
    )
