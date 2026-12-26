"""Generate a portrait from a fixed Qwen Image Edit reference crop on MLU590."""

from functools import partial
from pathlib import Path

from tianyi.models.image_to_image import run_cli
from tianyi.platforms.MLU_590.precision import set_precision


def main():
    import peft.tuners.lora.model as lora

    from tianyi.models.qwen_face_to_portrait import infer

    set_precision()
    lora.is_bnb_available = lora.is_bnb_4bit_available = lambda: False
    run_cli(
        partial(infer.load_original, offload_device="mlu:0"),
        infer.edit,
        Path(infer.__file__).with_name("config.json"),
        __doc__,
    )


if __name__ == "__main__":
    main()
