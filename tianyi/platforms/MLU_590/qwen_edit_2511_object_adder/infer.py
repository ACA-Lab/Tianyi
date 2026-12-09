"""Add objects to an image with the Qwen Image Edit 2511 Object Adder LoRA."""

import sys
from functools import partial
from pathlib import Path

from tianyi.models.image_to_image import run_cli
from tianyi.platforms.MLU_590.precision import set_precision


def main():
    for backend in ("transformer_engine", "xformers", "mistral_common"):
        sys.modules[backend] = None

    import peft.tuners.lora.model as lora

    from tianyi.models.qwen_edit_2511_object_adder import infer

    lora.is_bnb_available = lora.is_bnb_4bit_available = lambda: False
    set_precision()
    run_cli(
        partial(infer.load_pipeline, offload_device="mlu:0"),
        partial(infer.edit, image_list=True),
        Path(infer.__file__).with_name("config.json"),
        __doc__,
    )


if __name__ == "__main__":
    main()
