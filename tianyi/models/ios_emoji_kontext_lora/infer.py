"""Edit a source image with iOS Emoji Kontext LoRA."""

from functools import partial
from pathlib import Path

from tianyi.models.image_to_image import run_cli
from tianyi.models.kontext_dev.model import edit, load_pipeline

if __name__ == "__main__":
    run_cli(
        load_pipeline,
        partial(edit, prepare_image=None),
        Path(__file__).with_name("config.json"),
        __doc__,
    )
