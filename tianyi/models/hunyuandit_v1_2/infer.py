"""Generate images with HunyuanDiT v1.2."""

from pathlib import Path

import torch
from diffusers import HunyuanDiTPipeline
from huggingface_hub import snapshot_download

from tianyi.models.text_to_image import run_cli


def load_pipeline(config, *, device="cuda:0"):
    snapshot = snapshot_download(
        **config["checkpoint"], allow_patterns=config["component_files"]
    )
    return HunyuanDiTPipeline.from_pretrained(
        snapshot, torch_dtype=torch.float16, local_files_only=True
    ).to(device)


if __name__ == "__main__":
    run_cli(load_pipeline, Path(__file__).with_name("config.json"), __doc__)
