"""Repair JPEG compression artifacts with Kontext on MLU590."""

import sys
from functools import partial
from pathlib import Path
from unittest.mock import patch

import torch
from torch.nn.functional import scaled_dot_product_attention
from torch.overrides import TorchFunctionMode

from tianyi.models.image_to_image import run_cli
from tianyi.platforms.MLU_590.a100_noise import draw_edit_noise
from tianyi.platforms.MLU_590.kontext_dev import load_for_philox

CONFIG = (
    Path(__file__).resolve().parents[3]
    / "models/kontext_jpeg_compression_fix/config.json"
)


class VAEAttention(TorchFunctionMode):
    """Bound the temporary attention matrix for large source images."""

    def __torch_function__(self, func, types, args=(), kwargs=None):
        kwargs = kwargs or {}
        if func is not scaled_dot_product_attention or args[0].size(-2) <= 8192:
            return func(*args, **kwargs)

        query, key, value = args[:3]
        chunks = (
            func(chunk, key, value, *args[3:], **kwargs)
            for chunk in query.split(512, dim=-2)
        )
        return torch.cat(tuple(chunks), dim=-2)


def load_jpeg_pipeline(config):
    pipe, prefix = load_for_philox(config)
    embed = pipe.transformer.pos_embed
    forward = embed.forward

    def position(ids):
        cosine, sine = forward(ids.cpu())
        return cosine.to(ids.device), sine.to(ids.device)

    embed.forward = position
    encode = pipe.vae.encode

    def encode_image(*args, **kwargs):
        with VAEAttention():
            return encode(*args, **kwargs)

    pipe.vae.encode = encode_image
    return pipe, prefix


if __name__ == "__main__":
    for backend in (
        "apex",
        "bitsandbytes",
        "deepspeed",
        "transformer_engine",
        "xformers",
    ):
        sys.modules[backend] = None
    from diffusers.pipelines.flux import pipeline_flux_kontext

    from tianyi.models.kontext_dev.model import edit

    with patch.object(pipeline_flux_kontext, "randn_tensor", draw_edit_noise):
        run_cli(
            load_jpeg_pipeline,
            partial(edit, prepare_image=None, generator_device="mlu:0"),
            CONFIG,
            __doc__,
        )
