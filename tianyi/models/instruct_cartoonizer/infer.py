"""Edit source images with Instruction-Tuning SD Cartoonizer."""

from functools import partial
from pathlib import Path

from tianyi.models.image_to_image import run_cli
from tianyi.models.instruct_edit import edit, load_pipeline

if __name__ == "__main__":
    run_cli(
        load_pipeline,
        partial(edit, size=(512, 512)),
        Path(__file__).with_name("config.json"),
        __doc__,
    )
