"""Generate an image with AI Picasso's Emi SDXL pipeline."""

from pathlib import Path

import torch
from diffusers import EulerDiscreteScheduler, StableDiffusionXLPipeline
from huggingface_hub import snapshot_download

from tianyi.models.text_to_image import run_cli


def load_pipeline(config):
    checkpoint = snapshot_download(
        **config["checkpoint"], allow_patterns=config["component_files"]
    )
    pipe = StableDiffusionXLPipeline.from_pretrained(
        checkpoint,
        torch_dtype=torch.float16,
        use_safetensors=True,
        local_files_only=True,
    )
    pipe.scheduler = EulerDiscreteScheduler.from_config(config["scheduler"])
    return pipe.to("cuda:0")


if __name__ == "__main__":
    run_cli(load_pipeline, Path(__file__).with_name("config.json"), __doc__)
