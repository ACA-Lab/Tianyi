"""Turn a stylized character into a photograph with Qwen Image Edit 2511."""

from functools import partial
from pathlib import Path

from tianyi.models.image_to_image import run_cli
from tianyi.platforms.MLU_590.precision import set_precision


def main():
    import peft.tuners.lora.model as lora

    from tianyi.models.qwen_edit_2511_real_characters import infer

    set_precision()
    lora.is_bnb_available = lora.is_bnb_4bit_available = lambda: False
    run_cli(
        partial(infer.load_pipeline, offload_device="mlu:0"),
        infer.edit,
        Path(infer.__file__).with_name("config.json"),
        __doc__,
    )


if __name__ == "__main__":
    main()
