"""Transfer the style of a reference image with Qwen Edit 2511 on MLU590."""

import sys
from functools import partial
from pathlib import Path

import torch

from tianyi.models.image_to_image import run_cli
from tianyi.platforms.MLU_590.precision import set_precision


@torch.inference_mode()
def main():
    for backend in ("bitsandbytes", "deepspeed", "transformer_engine", "xformers"):
        sys.modules[backend] = None

    import peft.tuners.lora.model as lora

    from tianyi.models.qwen_edit_lora import EDIT_2511, edit_rgb_pair, load_single

    lora.is_bnb_available = lora.is_bnb_4bit_available = lambda: False
    set_precision()
    run_cli(
        partial(load_single, base=EDIT_2511, cpu_threads=8, device="mlu:0"),
        edit_rgb_pair,
        Path(__file__).resolve().parents[3]
        / "models/qwen_2511_style_transfer/config.json",
        __doc__,
        image_count=2,
    )


if __name__ == "__main__":
    main()
