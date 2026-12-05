"""Run FLUX.1-dev LoRAs with the MLU590 precision settings."""

from pathlib import Path

import torch_mlu  # noqa: F401
from diffusers.models.transformers import transformer_flux
from transformers.models.t5.modeling_t5 import T5LayerNorm

from tianyi.models.flux_lora_fp16 import load_pipeline
from tianyi.models.text_to_image import run_cli
from tianyi.platforms.MLU_590.flux_rope import rotary_tables

MODELS = Path(__file__).resolve().parents[2] / "models"


def _t5_norm_output(module, _inputs, output):
    # T5 keeps its output projections in FP32. The next MLU projection
    # requires the norm output to match the projection's FP16 weights.
    return output.to(module.weight.dtype)


def load_model(config):
    transformer_flux.get_1d_rotary_pos_embed = rotary_tables
    pipe = load_pipeline({**config, "upcast_vae": True}, device="mlu:0", fuse=True)
    for module in pipe.text_encoder_2.modules():
        if isinstance(module, T5LayerNorm):
            module.register_forward_hook(_t5_norm_output)
    return pipe


def run(model, description):
    run_cli(load_model, MODELS / model / "config.json", description)
