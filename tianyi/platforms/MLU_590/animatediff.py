"""Run AnimateDiff motion LoRAs with Diffusers on MLU590."""

from functools import partial
from pathlib import Path

from diffusers import DDIMScheduler
from diffusers.utils import export_to_video

from tianyi.models.animatediff_motion import load_pipeline
from tianyi.models.video_diffusion import run_cli
from tianyi.platforms.MLU_590.precision import set_precision


def run(model):
    config = Path(__file__).resolve().parents[2] / "models" / model / "config.json"
    set_precision()
    run_cli(
        partial(load_pipeline, scheduler_class=DDIMScheduler),
        config,
        save_video=export_to_video,
        offload_device="mlu:0",
    )
