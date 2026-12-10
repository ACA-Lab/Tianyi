"""Generate video with Zai CogVideoX-2B on MLU590."""

from functools import partial
from pathlib import Path

from diffusers import CogVideoXPipeline

from tianyi.models.cogvideo_checkpoint import load_pipeline
from tianyi.models.video_diffusion import run_cli
from tianyi.platforms.MLU_590.precision import set_precision

if __name__ == "__main__":
    set_precision()
    config = Path(__file__).resolve().parents[3] / "models/zai_cogvideox_2b/config.json"
    run_cli(
        partial(load_pipeline, pipeline_class=CogVideoXPipeline),
        config,
        resident_device="mlu:0",
        generator_device="mlu:0",
    )
