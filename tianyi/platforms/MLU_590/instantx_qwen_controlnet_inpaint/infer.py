"""Inpaint a full frame with InstantX Qwen Image ControlNet on MLU590."""

import sys
from functools import partial
from pathlib import Path

import torch

from tianyi.models.image_to_image import run_cli
from tianyi.platforms.MLU_590.precision import set_precision


def main():
    for backend in ("transformer_engine", "deepspeed", "xformers"):
        sys.modules[backend] = None

    from tianyi.models.instantx_qwen_controlnet_inpaint import infer

    set_precision()
    torch.set_num_threads(8)
    run_cli(
        partial(infer.load_pipeline, device="mlu:0"),
        partial(infer.edit, device="mlu:0"),
        Path(infer.__file__).with_name("config.json"),
        __doc__,
    )


if __name__ == "__main__":
    main()
