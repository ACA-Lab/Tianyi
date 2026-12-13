"""Generate images with the TensorArt SD3.5 Large TurboX pipeline."""

from pathlib import Path

import torch
from diffusers import StableDiffusion3Pipeline
from huggingface_hub import snapshot_download

from tianyi.models.text_to_image import run_cli


def load_pipeline(config, *, device=None):
    source = snapshot_download(**config["checkpoint"])
    pipe = StableDiffusion3Pipeline.from_pretrained(
        source, torch_dtype=torch.float16, local_files_only=True
    )
    pipe.enable_model_cpu_offload(device=device)
    pipe.vae.enable_tiling()
    return pipe


if __name__ == "__main__":
    run_cli(load_pipeline, Path(__file__).with_name("config.json"), __doc__)
