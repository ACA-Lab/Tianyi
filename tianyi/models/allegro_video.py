"""Load Allegro with its FP32 tiled VAE and BF16 transformer."""

import torch
from diffusers import AllegroPipeline, AutoencoderKLAllegro
from huggingface_hub import snapshot_download


def load_pipeline(config):
    if "cpu_threads" in config:
        torch.set_num_threads(config["cpu_threads"])
    source = snapshot_download(**config["checkpoint"])
    vae = AutoencoderKLAllegro.from_pretrained(
        source, subfolder="vae", torch_dtype=torch.float32, use_safetensors=True
    )
    pipe = AllegroPipeline.from_pretrained(
        source, vae=vae, torch_dtype=torch.bfloat16, use_safetensors=True
    )
    vae.enable_tiling()
    return pipe
