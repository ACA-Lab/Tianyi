"""Load an SDXL 1.0 LoRA on MLU590."""

from pathlib import Path

import torch
import torch_mlu  # noqa: F401
from diffusers import StableDiffusionXLPipeline
from huggingface_hub import hf_hub_download

from tianyi.models.text_to_image import run_cli

MODELS = Path(__file__).resolve().parents[2] / "models"


def load_pipeline(config):
    pipe = StableDiffusionXLPipeline.from_pretrained(
        "stabilityai/stable-diffusion-xl-base-1.0",
        revision="462165984030d82259a11f4367a4eed129e94a7b",
        torch_dtype=torch.float16,
        use_safetensors=True,
    )
    adapter = Path(hf_hub_download(**config["lora"]))
    pipe.load_lora_weights(str(adapter.parent), weight_name=adapter.name)
    return pipe.to("mlu:0")


def run(model, description):
    run_cli(load_pipeline, MODELS / model / "config.json", description)
