"""Generate images with Shakker AWPortrait-FL."""

from pathlib import Path

import torch
from diffusers import FluxPipeline
from huggingface_hub import snapshot_download

from tianyi.models.text_to_image import run_cli


def load_pipeline(config, *, device="cuda:0"):
    source = snapshot_download(**config["checkpoint"])
    pipe = FluxPipeline.from_pretrained(
        source, torch_dtype=torch.bfloat16, local_files_only=True
    )
    return pipe.to(device)


if __name__ == "__main__":
    run_cli(load_pipeline, Path(__file__).with_name("config.json"), __doc__)
