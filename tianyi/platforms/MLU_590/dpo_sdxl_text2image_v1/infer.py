"""Generate images with Diffusion-DPO SDXL on MLU590."""

import sys
from functools import partial
from pathlib import Path

import torch
from torch.nn import functional as F

from tianyi.models.text_to_image import run_cli
from tianyi.platforms.MLU_590.dpo_sdxl_text2image_v1.precision import (
    attention,
    use_dpo_precision,
)
from tianyi.platforms.MLU_590.precision import set_precision

CONFIG = (
    Path(__file__).resolve().parents[3] / "models/dpo_sdxl_text2image_v1/config.json"
)


def load_pipeline(config):
    from tianyi.models.dpo_sdxl_text2image_v1.infer import load_pipeline as load_dpo

    pipe = load_dpo(config, device="mlu:0")
    use_dpo_precision(pipe)
    return pipe


def generate(pipe, prompt, **sampling):
    from tianyi.models.dpo_sdxl_text2image_v1.infer import generate as render

    native = F.scaled_dot_product_attention
    F.scaled_dot_product_attention = partial(attention, native)
    try:
        return render(pipe, prompt, **sampling)
    finally:
        F.scaled_dot_product_attention = native


def main():
    for backend in ("deepspeed", "transformer_engine", "xformers"):
        sys.modules[backend] = None
    from diffusers.utils import import_utils

    import_utils._flash_attn_available = False
    import_utils._flash_attn_3_available = False
    import_utils._xformers_available = False
    set_precision()
    torch.set_num_threads(4)
    torch.set_num_interop_threads(1)
    run_cli(load_pipeline, CONFIG, __doc__, generate=generate)


if __name__ == "__main__":
    main()
