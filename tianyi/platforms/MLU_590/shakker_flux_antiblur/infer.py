"""Generate images with the Shakker FLUX AntiBlur LoRA on MLU590."""

import sys
from pathlib import Path

import torch

from tianyi.models.text_to_image import run_cli


def load_pipeline(config):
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

    from tianyi.models.diffusion_lora import load_fused_flux
    from tianyi.platforms.MLU_590.flux_rope import rotary_tables
    from tianyi.platforms.MLU_590.precision import set_precision

    torch.set_num_threads(4)
    set_precision()
    transformer_flux.get_1d_rotary_pos_embed = rotary_tables
    return load_fused_flux(config, device="mlu:0")


if __name__ == "__main__":
    model = Path(__file__).resolve().parents[3] / "models/shakker_flux_antiblur"
    run_cli(load_pipeline, model / "config.json", __doc__)
