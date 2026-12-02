"""Edit a source image with HXHY Realistic Kontext LoRA."""

from functools import partial
from pathlib import Path

from PIL import Image, ImageOps

from tianyi.models.image_to_image import run_cli
from tianyi.models.kontext_dev.model import edit, load_pipeline


def prepare_image(image, size):
    crop = image.crop((0, 0, image.width // 3, image.height))
    return ImageOps.fit(crop, size, method=Image.Resampling.LANCZOS)


if __name__ == "__main__":
    run_cli(
        load_pipeline,
        partial(edit, prepare_image=prepare_image),
        Path(__file__).with_name("config.json"),
        __doc__,
    )
