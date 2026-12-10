"""Colorize lineart with RefControl and a separate color reference on MLU590."""

import sys
from functools import partial
from pathlib import Path

from tianyi.models.image_to_image import run_cli
from tianyi.platforms.MLU_590.precision import set_precision


def main():
    sys.modules["transformer_engine"] = None
    set_precision()

    from peft.tuners.lora import model as lora_backend

    from tianyi.models.flux2_klein.model import load_pipeline
    from tianyi.models.klein_refcontrol_lineart.infer import edit

    lora_backend.is_bnb_available = lora_backend.is_bnb_4bit_available = lambda: False
    config = Path(__file__).resolve().parents[3] / "models" / Path(__file__).parent.name
    run_cli(
        partial(load_pipeline, offload_device="mlu:0"),
        edit,
        config / "config.json",
        __doc__,
        image_count=2,
    )


if __name__ == "__main__":
    main()
