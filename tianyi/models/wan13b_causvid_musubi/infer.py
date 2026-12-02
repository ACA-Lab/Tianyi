"""Generate four-step videos with Wan 1.3B and the CausVid Musubi adapter."""

from pathlib import Path

import torch
from diffusers import WanPipeline
from huggingface_hub import hf_hub_download, snapshot_download

from tianyi.models.video_diffusion import run_cli, write_rounded_video
from tianyi.models.wan13b_causvid_musubi.adapter import merge_adapter


def load_pipeline(config):
    torch.set_num_threads(4)
    pipe = WanPipeline.from_pretrained(
        snapshot_download(**config["checkpoint"]), torch_dtype=torch.bfloat16
    )
    merge_adapter(pipe.transformer, hf_hub_download(**config["adapter"]))
    return pipe


if __name__ == "__main__":
    run_cli(
        load_pipeline,
        Path(__file__).with_name("config.json"),
        save_video=write_rounded_video,
    )
