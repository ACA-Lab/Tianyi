"""Generate images with SPO SDXL 4k-p 10ep on MLU590."""

import sys
from functools import partial

import torch
from torch.nn import functional as F

from tianyi.models.text_to_image import generate_image, run_cli
from tianyi.platforms.MLU_590.precision import set_precision
from tianyi.platforms.MLU_590.spo_sdxl_4k_10ep.precision import (
    attention,
    use_spo_precision,
)


def load_pipeline(config):
    from tianyi.platforms.MLU_590.stable_diffusion_xl import load_pipeline as load_sdxl

    pipe = load_sdxl(config, scheduler=None, upcast_vae=False)
    use_spo_precision(pipe)
    return pipe


def generate(pipe, prompt, **sampling):
    native = F.scaled_dot_product_attention
    F.scaled_dot_product_attention = partial(attention, native)
    try:
        return generate_image(pipe, prompt, **sampling)
    finally:
        F.scaled_dot_product_attention = native


def main():
    for backend in ("deepspeed", "transformer_engine", "xformers"):
        sys.modules[backend] = None
    from diffusers.utils import import_utils

    from tianyi.platforms.MLU_590.stable_diffusion_xl import MODELS

    import_utils._xformers_available = False
    set_precision()
    torch.set_num_threads(8)
    torch.set_num_interop_threads(1)
    run_cli(
        load_pipeline,
        MODELS / "spo_sdxl_4k_10ep/config.json",
        __doc__,
        generate=generate,
    )


if __name__ == "__main__":
    main()
