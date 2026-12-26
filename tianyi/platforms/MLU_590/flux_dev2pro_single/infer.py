"""Generate images with FLUX Dev2Pro Single on MLU590."""

import sys
from functools import partial
from pathlib import Path

import torch

from tianyi.models.text_to_image import run_cli
from tianyi.platforms.MLU_590.precision import set_precision

CONFIG = Path(__file__).resolve().parents[3] / "models/flux_dev2pro_single/config.json"


def rotary_tables(forward, ids):
    # FLUX computes the frequencies in FP64 and returns FP32 tables.
    cos, sin = forward(ids.cpu())
    return cos.to(ids.device), sin.to(ids.device)


def t5_norm(weight, eps, value):
    variance = value.float().pow(2).mean(-1, keepdim=True)
    normalized = value * torch.rsqrt(variance + eps)
    return weight * normalized.to(weight.dtype)


def load_pipeline(config):
    for module in (
        "deepspeed",
        "xformers",
        "transformer_engine",
        "bitsandbytes",
        "apex",
    ):
        sys.modules[module] = None

    from tianyi.models.flux_checkpoint import load_pipeline as load_flux

    set_precision()
    pipe = load_flux(config, device="mlu:0")
    embedding = pipe.transformer.pos_embed
    embedding.forward = partial(rotary_tables, embedding.forward)
    eps = pipe.text_encoder_2.config.layer_norm_epsilon
    for name, layer in pipe.text_encoder_2.named_modules():
        if name.endswith("layer_norm"):
            layer.forward = partial(t5_norm, layer.weight, eps)
    return pipe


if __name__ == "__main__":
    run_cli(load_pipeline, CONFIG, __doc__)
