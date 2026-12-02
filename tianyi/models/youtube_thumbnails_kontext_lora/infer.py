"""Edit a source image with YouTube Thumbnails Kontext LoRA."""

from functools import partial
from pathlib import Path

from PIL import Image, ImageOps

from tianyi.models.image_to_image import run_cli
from tianyi.models.kontext_dev.model import edit, load_pipeline


def thumbnail_crop(image, size):
    return ImageOps.fit(
        image, size, method=Image.Resampling.LANCZOS, centering=(0.5, 0.25)
    )


if __name__ == "__main__":
    run_cli(
        load_pipeline,
        partial(edit, prepare_image=thumbnail_crop),
        Path(__file__).with_name("config.json"),
        __doc__,
    )
