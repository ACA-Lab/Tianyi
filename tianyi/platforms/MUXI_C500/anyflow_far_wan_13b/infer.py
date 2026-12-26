"""Generate a four-step AnyFlow FAR Wan 1.3B video on MetaX C500."""

from pathlib import Path

import torch
from far.pipelines.pipeline_far_wan_anyflow import FARWanAnyFlowPipeline

from tianyi.models.anyflow_far_wan_13b import infer
from tianyi.models.anyflow_video import load_components
from tianyi.models.video_diffusion import run_cli


def load_pipeline(config):
    torch.set_num_threads(8)
    return load_components(config, FARWanAnyFlowPipeline, vae_dtype=torch.float32).to(
        "cuda:0"
    )


if __name__ == "__main__":
    run_cli(load_pipeline, Path(infer.__file__).with_name("config.json"))
