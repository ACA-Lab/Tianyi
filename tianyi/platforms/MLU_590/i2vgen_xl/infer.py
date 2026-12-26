"""Animate an image with I2VGen-XL on MLU590."""

from functools import partial
from pathlib import Path

from diffusers import I2VGenXLPipeline

from tianyi.models.diffusers_video_checkpoint import load_pipeline
from tianyi.models.i2vgen_xl.infer import prepare_condition
from tianyi.models.video_diffusion import run_cli
from tianyi.platforms.MLU_590.precision import set_precision

if __name__ == "__main__":
    set_precision()
    config = Path(__file__).resolve().parents[3] / "models/i2vgen_xl/config.json"
    run_cli(
        partial(load_pipeline, pipeline_class=I2VGenXLPipeline),
        config,
        image_conditioned=True,
        prepare_condition=prepare_condition,
        offload_device="mlu:0",
    )
