"""Generate videos with the Wan 2.2 ScatMaster V2 T2V adapters."""

from functools import partial
from pathlib import Path

from diffusers import WanPipeline
from diffusers.utils import export_to_video

from tianyi.models.video_diffusion import run_cli
from tianyi.models.wan22_dual_lora import load_pipeline

if __name__ == "__main__":
    run_cli(
        partial(load_pipeline, pipeline_cls=WanPipeline),
        Path(__file__).with_name("config.json"),
        save_video=export_to_video,
    )
