"""Change the camera angle of an RGB image with Qwen Image Edit on MLU590."""

from functools import partial
from pathlib import Path

from tianyi.models.image_to_image import run_cli
from tianyi.platforms.MLU_590.precision import set_precision


def main():
    import diffusers.utils.import_utils as imports

    imports._xformers_available = False
    import diffusers_mlu  # noqa: F401
    import peft.tuners.lora.model as lora

    lora.is_bnb_available = lora.is_bnb_4bit_available = lambda: False
    from tianyi.models.qwen_edit_lora import edit_contained, load_lightning

    set_precision()
    config = (
        Path(__file__).resolve().parents[3]
        / "models/qwen_edit_multiple_angles/config.json"
    )
    run_cli(
        partial(load_lightning, offload_device="mlu:0"),
        edit_contained,
        config,
        __doc__,
    )


if __name__ == "__main__":
    main()
