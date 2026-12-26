"""Restore sharpness with Qwen Image Edit 2511 Unblur Upscale on MLU590."""

import sys
from functools import partial
from pathlib import Path

from tianyi.models.image_to_image import run_cli
from tianyi.platforms.MLU_590.precision import set_precision


def main():
    for backend in ("transformer_engine", "xformers", "mistral_common"):
        sys.modules[backend] = None

    from peft.tuners.lora import model as lora

    from tianyi.models.qwen_edit_2511_unblur_upscale import infer

    lora.is_bnb_available = lora.is_bnb_4bit_available = lambda: False
    set_precision()
    run_cli(
        partial(infer.load_pipeline, offload_device="mlu:0"),
        infer.edit,
        Path(infer.__file__).with_name("config.json"),
        __doc__,
    )


if __name__ == "__main__":
    main()
