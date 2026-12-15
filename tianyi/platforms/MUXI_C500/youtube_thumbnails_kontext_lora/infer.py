"""Run the YouTube Thumbnails adapter with a 1536×1024 input crop."""

from functools import partial
from pathlib import Path

import peft.tuners.lora.model as lora

from tianyi.models.image_to_image import run_cli
from tianyi.models.kontext_dev.model import edit, load_pipeline
from tianyi.models.youtube_thumbnails_kontext_lora import infer


def crop_thumbnail(image, output_size):
    return infer.thumbnail_crop(image, (1536, 1024))


if __name__ == "__main__":
    lora.is_bnb_available = lambda: False
    lora.is_bnb_4bit_available = lambda: False
    run_cli(
        load_pipeline,
        partial(edit, prepare_image=crop_thumbnail),
        Path(infer.__file__).with_name("config.json"),
        __doc__,
    )
