"""Apply the Qwen Image Edit 2509 Chibi Style LoRA on MLU590."""

from functools import partial
from pathlib import Path

from tianyi.models.image_to_image import run_cli
from tianyi.platforms.MLU_590.precision import set_precision


def main():
    import peft.tuners.lora.model as lora

    from tianyi.models.qwen_edit_chibi_style import infer

    set_precision()
    lora.is_bnb_available = lora.is_bnb_4bit_available = lambda: False
    run_cli(
        partial(infer.load_pipeline, offload_device="mlu:0"),
        partial(infer.edit, generator_device="mlu:0"),
        Path(infer.__file__).with_name("config.json"),
        __doc__,
    )


if __name__ == "__main__":
    main()
