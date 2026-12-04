"""Generate videos from an image and a prompt with VBVR-Wan2.2."""

from pathlib import Path

import torch
from diffusers import AutoencoderKLWan, WanImageToVideoPipeline
from diffusers.utils import export_to_video

from tianyi.models.video_diffusion import run_cli


def load_pipeline(config):
    vae = AutoencoderKLWan.from_pretrained(
        **config["base"], subfolder="vae", torch_dtype=torch.float32
    )
    return WanImageToVideoPipeline.from_pretrained(
        **config["base"], vae=vae, torch_dtype=torch.bfloat16
    )


if __name__ == "__main__":
    run_cli(
        load_pipeline,
        Path(__file__).with_name("config.json"),
        save_video=export_to_video,
        image_conditioned=True,
    )
