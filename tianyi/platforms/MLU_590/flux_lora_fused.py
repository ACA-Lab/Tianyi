"""Fuse a LoRA into FLUX.1-dev before moving it to MLU590."""

import sys

import torch


def prepare_runtime():
    # Keep native T5 normalization and PyTorch attention in the vendor image.
    for backend in (
        "xformers",
        "transformer_engine",
        "apex",
        "bitsandbytes",
        "deepspeed",
        "flash_attn",
    ):
        sys.modules[backend] = None

    from diffusers.models.transformers import transformer_flux

    from tianyi.platforms.MLU_590.flux_rope import rotary_tables
    from tianyi.platforms.MLU_590.precision import set_precision

    torch.set_num_threads(4)
    set_precision()
    transformer_flux.get_1d_rotary_pos_embed = rotary_tables


def load_pipeline(config):
    prepare_runtime()
    from tianyi.models.diffusion_lora import load_fused_flux

    return load_fused_flux(config, device="mlu:0")
