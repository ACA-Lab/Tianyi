"""Generate text-conditioned video with Mochi 1 Transformer 42."""

from pathlib import Path

import torch
from diffusers import MochiPipeline, MochiTransformer3DModel
from diffusers.utils import export_to_video
from huggingface_hub import snapshot_download

from tianyi.models.video_diffusion import run_cli


def load_pipeline(config):
    transformer = MochiTransformer3DModel.from_pretrained(
        snapshot_download(**config["checkpoint"]), torch_dtype=torch.bfloat16
    )
    pipe = MochiPipeline.from_pretrained(
        snapshot_download(**config["base"]),
        transformer=transformer,
        torch_dtype=torch.bfloat16,
    )
    pipe.vae.enable_tiling()
    return pipe


if __name__ == "__main__":
    run_cli(
        load_pipeline,
        Path(__file__).with_name("config.json"),
        save_video=export_to_video,
    )
