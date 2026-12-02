"""Generate text-conditioned video with SkyReels V2 DF 14B 540p."""

from pathlib import Path

import torch
from diffusers import (
    AutoModel,
    SkyReelsV2DiffusionForcingPipeline,
    UniPCMultistepScheduler,
)
from huggingface_hub import snapshot_download

from tianyi.models.video_diffusion import run_cli, write_truncated_video


def load_pipeline(config):
    root = snapshot_download(**config["checkpoint"])
    vae = AutoModel.from_pretrained(root, subfolder="vae", torch_dtype=torch.float32)
    pipe = SkyReelsV2DiffusionForcingPipeline.from_pretrained(
        root, vae=vae, torch_dtype=torch.bfloat16
    )
    pipe.scheduler = UniPCMultistepScheduler.from_config(
        pipe.scheduler.config, flow_shift=8.0
    )
    pipe.enable_group_offload(
        onload_device=torch.device("cuda"),
        offload_device=torch.device("cpu"),
        offload_type="block_level",
        num_blocks_per_group=1,
        non_blocking=True,
        use_stream=True,
        record_stream=True,
    )
    pipe.vae.enable_tiling()
    return pipe


if __name__ == "__main__":
    run_cli(
        load_pipeline,
        Path(__file__).with_name("config.json"),
        save_video=write_truncated_video,
    )
