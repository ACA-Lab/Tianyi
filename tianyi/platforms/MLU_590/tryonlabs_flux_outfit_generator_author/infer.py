"""Generate images with the TryOnLabs Outfit Generator LoRA on MLU590."""

import sys
from pathlib import Path

from tianyi.models.text_to_image import run_cli


def load_pipeline(config):
    # Use native T5 normalization and PyTorch attention on MLU.
    for module in (
        "apex",
        "deepspeed",
        "xformers",
        "transformer_engine",
        "bitsandbytes",
        "flash_attn",
    ):
        sys.modules[module] = None

    from diffusers.models.transformers import transformer_flux

    from tianyi.models.flux_lora_fp16 import load_pipeline as load_flux
    from tianyi.platforms.MLU_590.flux_rope import rotary_tables
    from tianyi.platforms.MLU_590.precision import set_precision

    set_precision()
    transformer_flux.get_1d_rotary_pos_embed = rotary_tables
    return load_flux(config, device="mlu:0")


if __name__ == "__main__":
    model = (
        Path(__file__).resolve().parents[3]
        / "models/tryonlabs_flux_outfit_generator_author"
    )
    run_cli(load_pipeline, model / "config.json", __doc__)
