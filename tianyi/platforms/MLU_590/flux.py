"""Place a Diffusers FLUX.1 pipeline on MLU590."""

import torch_mlu  # noqa: F401
from diffusers.models.transformers import transformer_flux
from transformers.models.t5.modeling_t5 import T5LayerNorm

from tianyi.models.flux_checkpoint import load_pipeline
from tianyi.platforms.MLU_590.flux_rope import rotary_tables


def _t5_norm_output(module, _inputs, output):
    # The FP32 T5 residual must return to FP16 before the next MLU projection.
    return output.to(module.weight.dtype)


def configure(pipe):
    transformer_flux.get_1d_rotary_pos_embed = rotary_tables
    for module in pipe.text_encoder_2.modules():
        if isinstance(module, T5LayerNorm):
            module.register_forward_hook(_t5_norm_output)
    return pipe


def load_checkpoint(config):
    options = {**config, "dtype": "float16", "cpu_offload": False, "upcast_vae": True}
    return configure(load_pipeline(options, device="mlu:0"))
