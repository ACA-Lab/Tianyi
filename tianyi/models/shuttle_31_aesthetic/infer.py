"""Generate images with Shuttle 3.1 Aesthetic."""

from pathlib import Path

import torch
from diffusers import DiffusionPipeline
from huggingface_hub import snapshot_download

from tianyi.models.text_to_image import run_cli


def load_pipeline(config, *, device=None):
    source = snapshot_download(**config["checkpoint"])
    pipe = DiffusionPipeline.from_pretrained(
        source, torch_dtype=torch.bfloat16, local_files_only=True
    )
    pipe.enable_model_cpu_offload(device=device)
    return pipe


if __name__ == "__main__":
    run_cli(load_pipeline, Path(__file__).with_name("config.json"), __doc__)
