"""Generate video with Crush Smol v0."""

from pathlib import Path

import torch
from diffusers import CogVideoXPipeline, CogVideoXTransformer3DModel
from huggingface_hub import snapshot_download

from tianyi.models.video_diffusion import run_cli


def load_pipeline(config, *, threads=8):
    torch.set_num_threads(threads)
    transformer = CogVideoXTransformer3DModel.from_pretrained(
        snapshot_download(**config["transformer"]), torch_dtype=torch.bfloat16
    )
    pipe = CogVideoXPipeline.from_pretrained(
        snapshot_download(**config["base"]),
        transformer=transformer,
        torch_dtype=torch.bfloat16,
        local_files_only=True,
    )
    pipe.vae.enable_tiling()
    pipe.vae.enable_slicing()
    return pipe


if __name__ == "__main__":
    run_cli(load_pipeline, Path(__file__).with_name("config.json"))
