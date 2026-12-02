"""Load the published Diffusers components for the full CogVideoX checkpoints."""

import torch
from huggingface_hub import snapshot_download


def load_pipeline(config, *, pipeline_class):
    snapshot = snapshot_download(**config["checkpoint"])
    pipe = pipeline_class.from_pretrained(
        snapshot, torch_dtype=getattr(torch, config["dtype"]), local_files_only=True
    )
    if config["vae_slicing"]:
        pipe.vae.enable_slicing()
    if config["vae_tiling"]:
        pipe.vae.enable_tiling()
    return pipe
