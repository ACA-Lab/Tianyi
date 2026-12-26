"""Generate images with PixArt-LCM-XL/2 1024 MS on MLU590."""

import sys
from functools import partial
from pathlib import Path

import torch
from torch.nn import functional as F
from torch.nn.attention import SDPBackend, sdpa_kernel

from tianyi.models.text_to_image import generate_image, run_cli
from tianyi.platforms.MLU_590.group_norm import use_fp16_group_norm
from tianyi.platforms.MLU_590.precision import set_precision

CONFIG = (
    Path(__file__).resolve().parents[3] / "models/pixart_lcm_xl_2_1024_ms/config.json"
)


def load_pipeline(config):
    from diffusers import LCMScheduler, PixArtAlphaPipeline

    from tianyi.models.pixart import load_pipeline as load_pixart
    from tianyi.platforms.MLU_590.pixart_lcm_xl_2_1024_ms.split_k import use_split_k

    pipe = load_pixart(
        config,
        pipeline_class=PixArtAlphaPipeline,
        scheduler_class=LCMScheduler,
        device="mlu:0",
    )
    use_fp16_group_norm(pipe.vae, dimensions=(3, 4))
    use_split_k(pipe.transformer)
    return pipe


def _attention(native, q, k, v, *args, **kwargs):
    if q.shape == k.shape == v.shape == (1, 1, 16384, 512):
        from tianyi.platforms.MLU_590.vae_efficient_attention import vae_attention

        return vae_attention(q, k, v, *args, **kwargs)
    with sdpa_kernel([SDPBackend.FLASH_ATTENTION, SDPBackend.EFFICIENT_ATTENTION]):
        return native(q, k, v, *args, **kwargs)


def generate(pipe, prompt, **sampling):
    native = F.scaled_dot_product_attention
    F.scaled_dot_product_attention = partial(_attention, native)
    try:
        return generate_image(pipe, prompt, **sampling)
    finally:
        F.scaled_dot_product_attention = native


def main():
    for backend in ("deepspeed", "transformer_engine", "xformers", "apex"):
        sys.modules[backend] = None
    from diffusers.utils import import_utils

    import_utils._xformers_available = False
    set_precision()
    torch.set_num_threads(8)
    torch.set_num_interop_threads(1)
    run_cli(load_pipeline, CONFIG, __doc__, generate=generate)


if __name__ == "__main__":
    main()
