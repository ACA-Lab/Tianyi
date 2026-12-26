"""Generate video with Mochi Dissolve LoRA."""

from pathlib import Path

import torch
from diffusers import MochiPipeline
from huggingface_hub import snapshot_download

from tianyi.models.video_diffusion import run_cli


def load_pipeline(config, *, resolve_checkpoint=None):
    torch.set_num_threads(4)
    checkpoint = (
        resolve_checkpoint(config)
        if resolve_checkpoint
        else snapshot_download(**config["checkpoint"])
    )
    pipe = MochiPipeline.from_pretrained(
        checkpoint,
        variant="bf16",
        torch_dtype=torch.bfloat16,
        local_files_only=True,
    )
    pipe.vae.enable_tiling()
    return pipe


if __name__ == "__main__":
    run_cli(load_pipeline, Path(__file__).with_name("config.json"))
