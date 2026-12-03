"""Generate a video with AnyFlow Wan 1.3B."""

from pathlib import Path

import torch
from far.pipelines.pipeline_wan_anyflow import WanAnyFlowPipeline

from tianyi.models.anyflow_video import load_components
from tianyi.models.video_diffusion import run_cli, write_truncated_video


def load_pipeline(config):
    pipe = load_components(
        config, WanAnyFlowPipeline, dtype=torch.float32, vae_dtype=torch.float32
    )
    return pipe.to(dtype=torch.bfloat16)


if __name__ == "__main__":
    run_cli(
        load_pipeline,
        Path(__file__).with_name("config.json"),
        save_video=write_truncated_video,
    )
