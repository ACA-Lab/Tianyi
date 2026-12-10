"""Generate video with the Lightricks LTX-Video 0.9.1 checkpoint on MLU590."""

from functools import partial
from pathlib import Path

import torch
from diffusers import LTXPipeline

from tianyi.models.diffusers_video_checkpoint import load_pipeline
from tianyi.models.video_diffusion import run_cli
from tianyi.platforms.MLU_590.precision import set_precision

if __name__ == "__main__":
    torch.set_num_threads(8)
    set_precision()
    config = Path(__file__).resolve().parents[3] / "models/ltx_video_091/config.json"
    run_cli(
        partial(load_pipeline, pipeline_class=LTXPipeline),
        config,
        placement_override="resident",
        resident_device="mlu:0",
        inference_context=torch.no_grad,
    )
