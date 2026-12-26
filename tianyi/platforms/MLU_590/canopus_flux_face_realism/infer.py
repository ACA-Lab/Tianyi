"""Generate images with the Canopus FaceRealism LoRA on MLU590."""

import sys
from pathlib import Path

import torch

from tianyi.models.text_to_image import run_cli
from tianyi.platforms.MLU_590.precision import set_precision


def load_pipeline(config):
    import peft.tuners.lora.model as lora_model

    from tianyi.models.diffusion_lora import load_lora_pipeline

    lora_model.is_bnb_available = lambda: False
    lora_model.is_bnb_4bit_available = lambda: False
    return load_lora_pipeline(config, device="mlu")


if __name__ == "__main__":
    for backend in ("deepspeed", "transformer_engine", "xformers"):
        sys.modules[backend] = None
    set_precision()
    torch.set_num_threads(4)
    config = (
        Path(__file__).resolve().parents[3]
        / "models/canopus_flux_face_realism/config.json"
    )
    run_cli(
        load_pipeline,
        config,
        __doc__,
        sampling_overrides={"generator_device": "mlu:0"},
    )
