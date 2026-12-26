"""Apply a material to a white render on MLU590."""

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
    from tianyi.models.qwen_edit_lora import edit_contained
    from tianyi.models.qwen_white_film_to_material.infer import load_pipeline

    set_precision()
    config = (
        Path(__file__).resolve().parents[3]
        / "models/qwen_white_film_to_material/config.json"
    )
    run_cli(
        partial(load_pipeline, offload_device="mlu:0"),
        edit_contained,
        config,
        __doc__,
    )


if __name__ == "__main__":
    main()
