"""Flatten and crop book photos with Qwen Image Edit 2509 on MLU590."""

import sys
from functools import partial
from pathlib import Path

import torch

from tianyi.models.image_to_image import run_cli
from tianyi.platforms.MLU_590.precision import set_precision


def place_on_mlu(pipe):
    pipe.transformer.to("mlu:0")
    pipe.text_encoder.to("mlu:0")
    pipe.vae.to("mlu:0")


def main():
    for backend in ("deepspeed", "transformer_engine", "xformers"):
        sys.modules[backend] = None

    from diffusers.utils import import_utils
    from peft.tuners.lora import model as lora

    from tianyi.models.qwen_edit_book_flatten import infer

    import_utils._xformers_available = False
    lora.is_bnb_available = lora.is_bnb_4bit_available = lambda: False
    torch.set_num_threads(8)
    set_precision()
    torch.mlu.set_device(0)
    run_cli(
        partial(infer.load_pipeline, place_pipeline=place_on_mlu),
        partial(infer.edit, generator_device="mlu"),
        Path(infer.__file__).with_name("config.json"),
        __doc__,
    )


if __name__ == "__main__":
    main()
