"""Generate video from text with the Wan2.2 TI2V 5B checkpoint."""

from pathlib import Path

import torch
from diffusers import AutoencoderKLWan, WanPipeline
from huggingface_hub import snapshot_download

from tianyi.models.video_diffusion import run_cli, write_rounded_video


def load_pipeline(config):
    checkpoint = snapshot_download(**config["checkpoint"])
    vae = AutoencoderKLWan.from_pretrained(
        checkpoint, subfolder="vae", torch_dtype=torch.float32
    )
    return WanPipeline.from_pretrained(
        checkpoint, vae=vae, torch_dtype=torch.bfloat16, local_files_only=True
    )


if __name__ == "__main__":
    run_cli(
        load_pipeline,
        Path(__file__).with_name("config.json"),
        save_video=write_rounded_video,
    )
