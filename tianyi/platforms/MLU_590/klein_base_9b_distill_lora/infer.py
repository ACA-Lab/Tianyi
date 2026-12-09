"""Edit an image with the FLUX.2 Klein Base 9B Distillation LoRA on MLU590."""

import sys
from functools import partial
from pathlib import Path

from tianyi.models.image_to_image import run_cli
from tianyi.platforms.MLU_590.precision import set_precision


def main():
    for backend in ("deepspeed", "transformer_engine", "xformers"):
        sys.modules[backend] = None

    import peft.tuners.lora.model as lora

    from tianyi.models.klein_base_9b_distill_lora import infer

    lora.is_bnb_available = lora.is_bnb_4bit_available = lambda: False
    set_precision()
    run_cli(
        partial(infer.load_pipeline, offload_device="mlu:0"),
        partial(infer.edit, generator_device="mlu:0"),
        Path(infer.__file__).with_name("config.json"),
        __doc__,
    )


if __name__ == "__main__":
    main()
