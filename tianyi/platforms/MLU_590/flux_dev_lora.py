"""Run FLUX.1-dev LoRAs with model CPU offload on MLU590."""

import sys
from pathlib import Path

from tianyi.models.text_to_image import run_cli


def load_pipeline(config):
    for module in (
        "deepspeed",
        "xformers",
        "transformer_engine",
        "bitsandbytes",
        "apex",
    ):
        sys.modules[module] = None

    import torch
    from diffusers.models.transformers import transformer_flux

    from tianyi.models.diffusion_lora import load_lora_pipeline
    from tianyi.platforms.MLU_590.flux_rope import rotary_tables
    from tianyi.platforms.MLU_590.precision import set_precision

    torch.set_num_threads(4)
    set_precision()
    transformer_flux.get_1d_rotary_pos_embed = rotary_tables
    pipe = load_lora_pipeline(config, device="mlu:0")
    if "adapter_scale" in config:
        pipe.set_adapters(
            pipe.get_active_adapters(), adapter_weights=[config["adapter_scale"]]
        )
    return pipe


def run(model, description):
    config = Path(__file__).resolve().parents[2] / "models" / model / "config.json"
    run_cli(
        load_pipeline,
        config,
        description,
        sampling_overrides={"generator_device": "mlu:0"},
    )
