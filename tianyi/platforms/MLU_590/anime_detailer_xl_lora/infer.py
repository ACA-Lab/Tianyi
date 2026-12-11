"""Generate images with Anime Detailer XL LoRA on MLU590."""

import sys
from functools import partial
from pathlib import Path

import torch
import torch_mlu  # noqa: F401

from tianyi.models.text_to_image import run_cli


def main():
    for backend in ("deepspeed", "transformer_engine", "xformers"):
        sys.modules[backend] = None

    from diffusers.utils import import_utils

    from tianyi.models.sdxl_lora import load_pipeline

    import_utils._xformers_available = False
    torch.backends.mlu.matmul.allow_tf32 = False
    torch.backends.cnnl.allow_tf32 = True
    config = (
        Path(__file__).resolve().parents[3]
        / "models/anime_detailer_xl_lora/config.json"
    )
    run_cli(
        partial(load_pipeline, device="mlu:0"),
        config,
        __doc__,
        sampling_overrides={"generator_device": "mlu:0"},
    )


if __name__ == "__main__":
    main()
