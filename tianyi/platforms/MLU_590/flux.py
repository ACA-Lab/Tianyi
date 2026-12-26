"""Place a Diffusers FLUX.1 pipeline on MLU590."""

import torch_mlu  # noqa: F401
from diffusers.models.transformers import transformer_flux

from tianyi.models.flux_checkpoint import load_pipeline
from tianyi.platforms.MLU_590.flux_rope import rotary_tables
from tianyi.platforms.MLU_590.t5 import use_weight_dtype_for_norms


def configure(pipe):
    transformer_flux.get_1d_rotary_pos_embed = rotary_tables
    use_weight_dtype_for_norms(pipe.text_encoder_2)
    return pipe


def load_checkpoint(config):
    options = {**config, "dtype": "float16", "cpu_offload": False, "upcast_vae": True}
    return configure(load_pipeline(options, device="mlu:0"))
