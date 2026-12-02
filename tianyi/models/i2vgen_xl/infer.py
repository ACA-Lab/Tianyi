"""Generate video with I2VGen-XL."""

from functools import partial
from pathlib import Path

from diffusers import I2VGenXLPipeline
from PIL import Image

from tianyi.models.diffusers_video_checkpoint import load_pipeline
from tianyi.models.video_diffusion import run_cli


def prepare_condition(image, sampling):
    size = (sampling["width"], sampling["height"])
    return {"image": image.resize(size, Image.Resampling.BICUBIC)}


if __name__ == "__main__":
    run_cli(
        partial(load_pipeline, pipeline_class=I2VGenXLPipeline),
        Path(__file__).with_name("config.json"),
        image_conditioned=True,
        prepare_condition=prepare_condition,
    )
