"""Upscale a photo with ChronoEdit 14B on MetaX C500."""

from functools import partial
from pathlib import Path

from tianyi.models.chronoedit import edit_frame, load_pipeline
from tianyi.models.image_to_image import run_cli

CONFIG = (
    Path(__file__).resolve().parents[3] / "models/chronoedit_14b_upscaler/config.json"
)

if __name__ == "__main__":
    run_cli(
        load_pipeline,
        partial(edit_frame, input_size=(384, 256)),
        CONFIG,
        __doc__,
    )
