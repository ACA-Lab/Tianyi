"""Generate images with the SD3.5 Large Photorealistic LoRA on an A100."""

from pathlib import Path

import torch
from diffusers import StableDiffusion3Pipeline
from huggingface_hub import hf_hub_download

from tianyi.models.modelscope_files import download_files
from tianyi.models.text_to_image import run_cli


def load_components(config, *, use_safetensors=None):
    pipeline = StableDiffusion3Pipeline.from_pretrained(
        download_files(**config["base"]),
        torch_dtype=torch.float16,
        use_safetensors=use_safetensors,
        local_files_only=True,
    )
    adapter = Path(hf_hub_download(**config["adapter"]))
    pipeline.load_lora_weights(str(adapter.parent), weight_name=adapter.name)
    return pipeline


def load_pipeline(config):
    return load_components(config).to("cuda:0")


if __name__ == "__main__":
    run_cli(load_pipeline, Path(__file__).with_name("config.json"), __doc__)
