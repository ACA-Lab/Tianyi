"""Generate video with Wan2.2 I2V A14B Lightning."""

from pathlib import Path

import torch
from diffusers import AutoencoderKLWan, UniPCMultistepScheduler, WanImageToVideoPipeline
from huggingface_hub import snapshot_download

from tianyi.models.video_diffusion import run_cli, write_rounded_video


def load_pipeline(config):
    checkpoint = snapshot_download(**config["checkpoint"])
    vae = AutoencoderKLWan.from_pretrained(
        checkpoint, subfolder="vae", torch_dtype=torch.float32
    )
    pipe = WanImageToVideoPipeline.from_pretrained(
        checkpoint, vae=vae, torch_dtype=torch.bfloat16, local_files_only=True
    )
    pipe.scheduler = UniPCMultistepScheduler.from_config(
        pipe.scheduler.config, flow_shift=8.0
    )
    return pipe


if __name__ == "__main__":
    run_cli(
        load_pipeline,
        Path(__file__).with_name("config.json"),
        image_conditioned=True,
        save_video=write_rounded_video,
    )
