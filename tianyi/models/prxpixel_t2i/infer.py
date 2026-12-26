"""Generate images with PRXPixel T2I."""

from pathlib import Path

import torch
from diffusers import PRXPixelPipeline
from huggingface_hub import snapshot_download

from tianyi.models.text_to_image import run_cli


def load_pipeline(config, *, offload_device="cuda"):
    snapshot = snapshot_download(
        **config["checkpoint"], allow_patterns=config["component_files"]
    )
    pipe = PRXPixelPipeline.from_pretrained(
        snapshot, torch_dtype=torch.bfloat16, local_files_only=True
    )
    pipe.enable_model_cpu_offload(device=offload_device)
    return pipe


if __name__ == "__main__":
    run_cli(load_pipeline, Path(__file__).with_name("config.json"), __doc__)
