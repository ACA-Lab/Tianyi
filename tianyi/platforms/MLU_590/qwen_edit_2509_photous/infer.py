"""Apply the Photous LoRA to Qwen Image Edit 2509 on MLU590."""

from functools import partial
from pathlib import Path

from tianyi.models.image_to_image import run_cli
from tianyi.platforms.MLU_590.precision import set_precision


def main():
    import peft.tuners.lora.model as lora

    from tianyi.models.qwen_edit_2509_photous import infer

    lora.is_bnb_available = lora.is_bnb_4bit_available = lambda: False
    set_precision()
    run_cli(
        partial(infer.load_pipeline, device="mlu:0"),
        infer.edit,
        Path(infer.__file__).with_name("config.json"),
        __doc__,
    )


if __name__ == "__main__":
    main()
