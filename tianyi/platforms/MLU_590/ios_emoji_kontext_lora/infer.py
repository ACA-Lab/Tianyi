"""Stylize a source image with Emoji Kontext LoRA on MLU590."""

import sys
from functools import partial
from pathlib import Path

import torch
from torch.nn.attention import SDPBackend, sdpa_kernel
from torch.nn.functional import scaled_dot_product_attention
from torch.overrides import TorchFunctionMode

from tianyi.models.image_to_image import run_cli
from tianyi.platforms.MLU_590.kontext_dev import load_pipeline

CONFIG = (
    Path(__file__).resolve().parents[3] / "models/ios_emoji_kontext_lora/config.json"
)


class VAEAttention(TorchFunctionMode):
    """Use the full key and value tensors with 512 query rows at a time."""

    def __torch_function__(self, func, types, args=(), kwargs=None):
        kwargs = kwargs or {}
        if func is not scaled_dot_product_attention or args[1].size(-2) <= 32768:
            return func(*args, **kwargs)

        query, key, value = args[:3]
        output = torch.empty_like(query)
        with sdpa_kernel(SDPBackend.MATH):
            for start in range(0, query.size(-2), 512):
                tile = slice(start, start + 512)
                output[..., tile, :] = func(query[..., tile, :], key, value)
        return output


def load_emoji(config):
    pipe, prefix = load_pipeline(config)
    encode = pipe.vae.encode

    def encode_image(*args, **kwargs):
        with VAEAttention():
            return encode(*args, **kwargs)

    pipe.vae.encode = encode_image
    return pipe, prefix


if __name__ == "__main__":
    for backend in ("deepspeed", "transformer_engine", "xformers"):
        sys.modules[backend] = None
    from tianyi.models.kontext_dev.model import edit

    run_cli(
        load_emoji,
        partial(edit, prepare_image=None, generator_device="mlu:0"),
        CONFIG,
        __doc__,
    )
