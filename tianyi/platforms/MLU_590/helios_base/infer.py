"""Generate a video with Helios-Base on MLU590."""

from functools import partial
from pathlib import Path

from diffusers import HeliosPipeline

from tianyi.models.video_diffusion import run_cli, write_video
from tianyi.platforms.MLU_590.helios_pyramid import inference, load_pipeline

CONFIG = Path(__file__).resolve().parents[3] / "models/helios_base/config.json"

if __name__ == "__main__":
    run_cli(
        partial(load_pipeline, pipeline_class=HeliosPipeline),
        CONFIG,
        save_video=write_video,
        placement_override="resident",
        resident_device="mlu:0",
        inference_context=partial(inference, patch_covariance=False),
    )
