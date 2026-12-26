"""Transfer a mannequin pose to a portrait on MLU590."""

import sys
from functools import partial
from pathlib import Path

from tianyi.models.image_to_image import run_cli
from tianyi.platforms.MLU_590.precision import set_precision


def main():
    sys.modules["transformer_engine"] = None
    set_precision()

    from peft.tuners.lora import model as lora_backend

    from tianyi.models.flux2_klein.model import edit_pair, load_pipeline

    lora_backend.is_bnb_available = lora_backend.is_bnb_4bit_available = lambda: False
    config = Path(__file__).resolve().parents[3] / "models" / Path(__file__).parent.name
    run_cli(
        partial(load_pipeline, cpu_threads=4, sequential=True, offload_device="mlu:0"),
        partial(edit_pair, size=(512, 512)),
        config / "config.json",
        __doc__,
        image_count=2,
    )


if __name__ == "__main__":
    main()
