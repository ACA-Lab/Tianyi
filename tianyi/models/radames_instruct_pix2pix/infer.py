"""Edit source images with Radames InstructPix2Pix image-to-image."""

from functools import partial
from pathlib import Path

from tianyi.models.image_to_image import run_cli
from tianyi.models.instruct_edit import edit, load_pipeline

if __name__ == "__main__":
    run_cli(
        load_pipeline,
        partial(edit, transpose_exif=True),
        Path(__file__).with_name("config.json"),
        __doc__,
    )
