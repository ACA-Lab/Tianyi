"""Generate portraits with the two Boreal adapters for Qwen-Image on MLU590."""

import os
from pathlib import Path

from tianyi.models.text_to_image import run_cli

CONFIG = Path(__file__).resolve().parents[3] / "models/boreal_qwen_image/config.json"


def load_pipeline(config):
    os.environ.pop("TORCH_ALLOW_TF32_CNMATMUL_OVERRIDE", None)

    import torch

    from tianyi.platforms.MLU_590.precision import set_precision

    torch.set_num_threads(4)
    set_precision()
    import peft.tuners.lora.model as lora

    from tianyi.models.qwen_image_lora import build_pipeline

    lora.is_bnb_available = lambda: False
    lora.is_bnb_4bit_available = lambda: False
    pipe = build_pipeline(config)
    pipe.enable_sequential_cpu_offload(device="mlu:0")
    return pipe


if __name__ == "__main__":
    run_cli(load_pipeline, CONFIG, __doc__)
