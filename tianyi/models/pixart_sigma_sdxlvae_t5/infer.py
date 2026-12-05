"""Generate images with the PixArt Sigma T5, SDXL VAE and official Sigma transformer."""

from pathlib import Path

import torch
from diffusers import (
    DPMSolverMultistepScheduler,
    PixArtAlphaPipeline,
    Transformer2DModel,
)
from huggingface_hub import snapshot_download

from tianyi.models.autoencoder import Float32Decoder
from tianyi.models.text_to_image import run_cli


def load_pipeline(config, *, device="cuda:0"):
    base = snapshot_download(
        **config["checkpoint"], allow_patterns=config["component_files"]
    )
    source = config["transformer"]
    checkpoint = snapshot_download(
        **source["checkpoint"], allow_patterns=source["component_files"]
    )
    transformer = Transformer2DModel.from_pretrained(
        checkpoint,
        subfolder="transformer",
        torch_dtype=torch.float16,
        local_files_only=True,
    )
    vae = Float32Decoder.from_pretrained(
        base, subfolder="vae", torch_dtype=torch.float16, local_files_only=True
    )
    pipe = PixArtAlphaPipeline.from_pretrained(
        base,
        transformer=transformer,
        vae=vae,
        torch_dtype=torch.float16,
        local_files_only=True,
    )
    pipe.scheduler = DPMSolverMultistepScheduler.from_config(config["scheduler"])
    pipe.to(device)
    pipe.vae.float()
    pipe.vae.register_to_config(force_upcast=False)
    return pipe


if __name__ == "__main__":
    run_cli(load_pipeline, Path(__file__).with_name("config.json"), __doc__)
