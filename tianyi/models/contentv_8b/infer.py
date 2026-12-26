"""Generate text-to-video clips with ByteDance ContentV-8B."""

from pathlib import Path

import torch
from contentv_pipeline import ContentVPipeline
from contentv_transformer import SD3Transformer3DModel
from diffusers import AutoencoderKLWan
from diffusers.utils import export_to_video
from huggingface_hub import snapshot_download

from tianyi.models.video_diffusion import run_cli


def load_pipeline(config):
    checkpoint = snapshot_download(**config["model"])
    options = {"torch_dtype": torch.bfloat16, "local_files_only": True}
    vae = AutoencoderKLWan.from_pretrained(
        checkpoint, subfolder="vae", torch_dtype=torch.float32, local_files_only=True
    )
    transformer = SD3Transformer3DModel.from_pretrained(
        checkpoint, subfolder="transformer", **options
    )
    return ContentVPipeline.from_pretrained(
        checkpoint, vae=vae, transformer=transformer, **options
    )


def main(*, offload_device=None):
    run_cli(
        load_pipeline,
        Path(__file__).with_name("config.json"),
        save_video=export_to_video,
        offload_device=offload_device,
    )


if __name__ == "__main__":
    main()
