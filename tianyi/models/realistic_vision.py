"""Load a Realistic Vision checkpoint with its sampler and optional external VAE."""

import diffusers
import torch
from diffusers import AutoencoderKL
from huggingface_hub import snapshot_download

from tianyi.models.stable_diffusion import load_pipeline as load_sd_pipeline


def load_pipeline(config, device="cuda:0"):
    components = {}
    if "vae" in config:
        directory = snapshot_download(
            **config["vae"],
            allow_patterns=["config.json", "diffusion_pytorch_model.safetensors"],
        )
        components["vae"] = AutoencoderKL.from_pretrained(
            directory, torch_dtype=torch.float16, local_files_only=True
        )
    pipe = load_sd_pipeline(config, device="cpu", **components)
    scheduler = config["scheduler"]
    cls = getattr(diffusers, scheduler["class"])
    pipe.scheduler = cls.from_config(pipe.scheduler.config, **scheduler["settings"])
    return pipe.to(device)
