"""Generate video with CogVideoX1.5 Prompt Camera Motion."""

from functools import partial
from pathlib import Path

from diffusers import CogVideoXImageToVideoPipeline
from diffusers.utils import export_to_video
from PIL import Image

from tianyi.models.diffusers_video_checkpoint import load_pipeline
from tianyi.models.video_diffusion import run_cli


def prepare_condition(image, sampling):
    size = (sampling["width"], sampling["height"])
    return {"image": image.resize(size, Image.Resampling.BICUBIC)}


def main():
    run_cli(
        partial(load_pipeline, pipeline_class=CogVideoXImageToVideoPipeline),
        Path(__file__).with_name("config.json"),
        save_video=export_to_video,
        image_conditioned=True,
        prepare_condition=prepare_condition,
    )


if __name__ == "__main__":
    main()
