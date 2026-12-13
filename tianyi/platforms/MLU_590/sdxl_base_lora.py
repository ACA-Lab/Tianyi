"""Run SDXL 1.0 LoRAs with the A100 base weights on MLU590."""

import sys
from pathlib import Path

from tianyi.models.text_to_image import run_cli


def load_pipeline(config):
    sys.modules.update(
        apex=None,
        bitsandbytes=None,
        deepspeed=None,
        transformer_engine=None,
        xformers=None,
    )
    import torch

    from tianyi.models.diffusion_lora import load_lora_pipeline
    from tianyi.platforms.MLU_590.precision import set_precision

    torch.set_num_threads(4)
    set_precision()
    pipe = load_lora_pipeline(config, device="mlu:0")
    if "lora_scale" in config:
        pipe.set_adapters(
            pipe.get_active_adapters(), adapter_weights=[config["lora_scale"]]
        )
    return pipe


def run(model, description):
    config = Path(__file__).resolve().parents[2] / "models" / model / "config.json"
    run_cli(load_pipeline, config, description)
