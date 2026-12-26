"""Generate images with Trainer Sprite Pixel Art on MLU590."""

from functools import partial
from pathlib import Path
from unittest.mock import patch

import torch
import torch.nn.functional as F

from tianyi.models.text_to_image import generate_image, run_cli
from tianyi.platforms.MLU_590 import sdxl_base_lora


def load_pipeline(config):
    pipe = sdxl_base_lora.load_pipeline(config)
    return sdxl_base_lora.apply_fp16_unet(pipe, native_norm=True)


def attention(sdpa, query, key, value, *args, scale=None, **kwargs):
    if query.dtype == torch.float16:
        # Round the scale in FP16 before splitting it between Q and K.
        scale = query.size(-1) ** -0.5 if scale is None else scale
        factor = query.new_tensor(scale).sqrt()
        query = query * factor
        key = key * factor
        scale = 1.0
    return sdpa(query, key, value, *args, scale=scale, **kwargs)


def generate(pipe, prompt, **sampling):
    sdpa = partial(attention, F.scaled_dot_product_attention)
    with patch.object(F, "scaled_dot_product_attention", sdpa):
        return generate_image(pipe, prompt, **sampling)


if __name__ == "__main__":
    config = Path(__file__).with_name("config.json")
    run_cli(load_pipeline, config, __doc__, generate=generate)
