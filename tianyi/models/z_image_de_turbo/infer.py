"""Generate images with Z-Image De-Turbo."""

from pathlib import Path

import torch
from diffusers import ZImagePipeline, ZImageTransformer2DModel
from huggingface_hub import snapshot_download

from tianyi.models.text_to_image import run_cli


def load_pipeline(config, *, device=None, offload=True):
    base = snapshot_download(**config["base"])
    weights = snapshot_download(**config["checkpoint"])
    transformer = ZImageTransformer2DModel.from_pretrained(
        weights,
        subfolder="transformer",
        torch_dtype=torch.bfloat16,
        local_files_only=True,
    )
    pipe = ZImagePipeline.from_pretrained(
        base, transformer=transformer, torch_dtype=torch.bfloat16, local_files_only=True
    )
    if offload:
        pipe.enable_model_cpu_offload(device=device)
    return pipe


if __name__ == "__main__":
    run_cli(load_pipeline, Path(__file__).with_name("config.json"), __doc__)
