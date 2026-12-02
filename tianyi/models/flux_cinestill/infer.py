"""Generate images with the CineStill LoRA on FLUX.1-dev."""

from pathlib import Path

import torch
from diffusers import FluxPipeline
from huggingface_hub import hf_hub_download

from tianyi.models.modelscope_files import download_files
from tianyi.models.text_to_image import run_cli


def load_pipeline(config):
    base = download_files(**config["base"])
    pipe = FluxPipeline.from_pretrained(
        base, torch_dtype=torch.bfloat16, local_files_only=True
    )
    pipe.enable_model_cpu_offload()
    adapter = Path(hf_hub_download(**config["lora"]))
    pipe.load_lora_weights(str(adapter.parent), weight_name=adapter.name)
    return pipe


if __name__ == "__main__":
    run_cli(load_pipeline, Path(__file__).with_name("config.json"), __doc__)
