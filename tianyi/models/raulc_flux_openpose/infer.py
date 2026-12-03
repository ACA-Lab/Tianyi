"""Generate images from pose maps with the native XFlux ControlNet."""

from functools import partial
from pathlib import Path

from PIL import Image

from tianyi.models.image_to_image import run_cli
from tianyi.models.xlabs_controlnet.model import generate, load_pipeline


def pose_map(_config):
    def resize(image, width, height):
        return image.resize((width, height), Image.Resampling.BICUBIC)

    return resize


if __name__ == "__main__":
    run_cli(
        partial(load_pipeline, annotator=pose_map),
        generate,
        Path(__file__).with_name("config.json"),
        __doc__,
    )
