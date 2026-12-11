"""Generate images with the FLUX Fashion Hut Modeling LoRA on MLU590."""

import sys
from pathlib import Path

import torch

from tianyi.models.text_to_image import run_cli
from tianyi.platforms.MLU_590.precision import set_precision


def load_pipeline(config):
    import peft.tuners.lora.model as lora_model

    from tianyi.models.flux_lora_fp16 import load_pipeline as load_flux

    lora_model.is_bnb_available = lambda: False
    lora_model.is_bnb_4bit_available = lambda: False
    # Use the checkpoint's scheduler, as in the validated MLU run.
    options = {**config}
    options.pop("scheduler")
    return load_flux(options, device="mlu:0")


if __name__ == "__main__":
    for backend in ("deepspeed", "xformers", "transformer_engine", "apex"):
        sys.modules[backend] = None
    set_precision()
    torch.set_num_threads(4)
    config = (
        Path(__file__).resolve().parents[3]
        / "models/prithiv_flux_fashion_hut/config.json"
    )
    run_cli(load_pipeline, config, __doc__)
