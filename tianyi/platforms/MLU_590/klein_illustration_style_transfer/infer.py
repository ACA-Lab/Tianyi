"""Transfer illustration style between two images on MLU590."""

import sys

from tianyi.models.image_to_image import run_cli
from tianyi.platforms.MLU_590.precision import set_precision


def prepare_runtime():
    sys.modules["transformer_engine"] = None
    set_precision()


def load_model(config):
    import peft.tuners.lora.model as lora

    from tianyi.models.klein_illustration_style_transfer.infer import load_pipeline

    lora.is_bnb_available = lora.is_bnb_4bit_available = lambda: False
    return load_pipeline(config, device="mlu:0")


def main():
    prepare_runtime()
    from tianyi.models.klein_illustration_style_transfer.infer import CONFIG, edit

    run_cli(load_model, edit, CONFIG, __doc__, image_count=2)


if __name__ == "__main__":
    main()
