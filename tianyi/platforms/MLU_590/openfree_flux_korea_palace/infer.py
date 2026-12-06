"""Generate an image with the FLUX Korea Palace LoRA on MLU590."""

from pathlib import Path

import torch
from diffusers.models.transformers import transformer_flux

from tianyi.models.diffusion_lora import load_offloaded_flux
from tianyi.models.text_to_image import run_cli
from tianyi.platforms.MLU_590.flux_rope import rotary_tables
from tianyi.platforms.MLU_590.precision import set_precision

MODEL = Path(__file__).resolve().parents[3] / "models/openfree_flux_korea_palace"


def load_pipeline(config):
    torch.set_num_threads(4)
    set_precision()
    transformer_flux.get_1d_rotary_pos_embed = rotary_tables
    return load_offloaded_flux(config, device="mlu")


if __name__ == "__main__":
    run_cli(load_pipeline, MODEL / "config.json", __doc__)
