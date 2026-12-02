"""Load the Wan VACE transformer and full-precision VAE."""

import torch
from diffusers import AutoencoderKLWan, WanVACEPipeline
from huggingface_hub import snapshot_download


def load_pipeline(config, **kwargs):
    checkpoint = snapshot_download(**config["checkpoint"])
    vae = AutoencoderKLWan.from_pretrained(
        checkpoint, subfolder="vae", torch_dtype=torch.float32
    )
    return WanVACEPipeline.from_pretrained(
        checkpoint, vae=vae, torch_dtype=torch.bfloat16, local_files_only=True, **kwargs
    )
