"""Generate images with the FLUX ChatGPT Ghibli LoRA on MLU590."""

import sys
from pathlib import Path

import torch
import torch_mlu  # noqa: F401

from tianyi.models.text_to_image import run_cli


def load_pipeline(config):
    import peft.tuners.lora.model as lora_model

    from tianyi.models.diffusion_lora import load_lora_pipeline

    lora_model.is_bnb_available = lambda: False
    lora_model.is_bnb_4bit_available = lambda: False
    options = {**config, "load_options": {"use_safetensors": True}}
    return load_lora_pipeline(options, device="mlu")


if __name__ == "__main__":
    for backend in ("deepspeed", "transformer_engine", "xformers"):
        sys.modules[backend] = None
    torch.backends.mlu.matmul.allow_tf32 = False
    torch.backends.cnnl.allow_tf32 = True
    torch.set_num_threads(4)
    config = (
        Path(__file__).resolve().parents[3] / "models/openfree_flux_ghibli/config.json"
    )
    run_cli(
        load_pipeline,
        config,
        __doc__,
        sampling_overrides={"generator_device": "mlu:0"},
    )
