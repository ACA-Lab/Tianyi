"""Generate an image with AI Picasso's Emi SDXL pipeline."""

from pathlib import Path

import torch
from diffusers import EulerAncestralDiscreteScheduler, StableDiffusionXLPipeline
from huggingface_hub import snapshot_download

from tianyi.models.text_to_image import run_cli


def load_pipeline(config, device="cuda:0"):
    checkpoint = snapshot_download(
        **config["checkpoint"], allow_patterns=config["component_files"]
    )
    pipe = StableDiffusionXLPipeline.from_pretrained(
        checkpoint,
        torch_dtype=torch.float16,
        use_safetensors=True,
        local_files_only=True,
    )
    pipe.scheduler = EulerAncestralDiscreteScheduler.from_config(pipe.scheduler.config)
    return pipe.to(device)


if __name__ == "__main__":
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    run_cli(load_pipeline, Path(__file__).with_name("config.json"), __doc__)
