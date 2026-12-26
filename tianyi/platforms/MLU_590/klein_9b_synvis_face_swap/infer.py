"""Transfer a synthetic face onto a second synthetic subject on MLU590."""

import sys
from functools import partial
from pathlib import Path

from tianyi.models.image_to_image import run_cli
from tianyi.platforms.MLU_590.precision import set_precision


def load_model(config):
    import peft.tuners.lora.model as lora

    from tianyi.models.flux2_klein.model import load_pipeline

    lora.is_bnb_available = lora.is_bnb_4bit_available = lambda: False
    return load_pipeline(config, cpu_threads=4, sequential=True, offload_device="mlu:0")


def main():
    sys.modules["deepspeed"] = None
    sys.modules["transformer_engine"] = None
    sys.modules["xformers"] = None
    set_precision()
    from tianyi.models.flux2_klein.model import edit_pair

    config = (
        Path(__file__).resolve().parents[3]
        / "models/klein_9b_synvis_face_swap/config.json"
    )
    run_cli(
        load_model, partial(edit_pair, size=(512, 512)), config, __doc__, image_count=2
    )


if __name__ == "__main__":
    main()
