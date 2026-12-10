"""Generate video with THUDM CogVideoX-2B on MLU590."""

from functools import partial
from pathlib import Path

import torch
from diffusers import CogVideoXPipeline
from diffusers.utils import export_to_video

from tianyi.models.cogvideo_checkpoint import load_pipeline
from tianyi.models.video_diffusion import run_cli
from tianyi.platforms.MLU_590.precision import set_precision

if __name__ == "__main__":
    torch.set_num_threads(8)
    set_precision()
    config = (
        Path(__file__).resolve().parents[3] / "models/thudm_cogvideox_2b/config.json"
    )
    run_cli(
        partial(load_pipeline, pipeline_class=CogVideoXPipeline),
        config,
        save_video=export_to_video,
        offload_device="mlu:0",
        generator_device="mlu:0",
    )
