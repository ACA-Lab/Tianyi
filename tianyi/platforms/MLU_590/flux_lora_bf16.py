"""Load FLUX.1-dev with a BF16 adapter and native MLU rotary inputs."""

import torch
from diffusers.models.transformers import transformer_flux

from tianyi.models.diffusion_lora import load_offloaded_flux
from tianyi.platforms.MLU_590.flux_rope import rotary_tables
from tianyi.platforms.MLU_590.precision import set_precision


def load_pipeline(config):
    torch.set_num_threads(4)
    set_precision()
    transformer_flux.get_1d_rotary_pos_embed = rotary_tables
    return load_offloaded_flux(config, device="mlu")
