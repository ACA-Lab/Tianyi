"""Generate images with Kolors."""

from pathlib import Path

import torch
from diffusers import KolorsPipeline
from huggingface_hub import snapshot_download

from tianyi.models.text_to_image import run_cli


def load_pipeline(config, *, device=None):
    snapshot = snapshot_download(
        **config["checkpoint"], allow_patterns=config["component_files"]
    )
    pipe = KolorsPipeline.from_pretrained(
        snapshot, torch_dtype=torch.float16, local_files_only=True
    )
    if device is not None:
        return pipe.to(device)
    pipe.enable_model_cpu_offload()
    return pipe


if __name__ == "__main__":
    run_cli(load_pipeline, Path(__file__).with_name("config.json"), __doc__)
