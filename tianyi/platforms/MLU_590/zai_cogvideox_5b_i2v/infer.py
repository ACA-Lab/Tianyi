"""Generate video from an image with Zai CogVideoX-5B I2V on MLU590."""

from functools import partial
from pathlib import Path

from diffusers import CogVideoXImageToVideoPipeline

from tianyi.models.cogvideo_checkpoint import load_pipeline
from tianyi.models.video_diffusion import run_cli
from tianyi.platforms.MLU_590.precision import set_precision

if __name__ == "__main__":
    set_precision()
    config = (
        Path(__file__).resolve().parents[3] / "models/zai_cogvideox_5b_i2v/config.json"
    )
    run_cli(
        partial(load_pipeline, pipeline_class=CogVideoXImageToVideoPipeline),
        config,
        image_conditioned=True,
        placement_override="resident",
        resident_device="mlu:0",
        generator_device="mlu:0",
    )
