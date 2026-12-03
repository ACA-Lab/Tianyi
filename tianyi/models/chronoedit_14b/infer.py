"""Edit one source using NVIDIA's ChronoEdit."""

from functools import partial
from pathlib import Path

from tianyi.models.chronoedit import edit_frame, load_pipeline
from tianyi.models.image_to_image import run_cli

if __name__ == "__main__":
    run_cli(
        load_pipeline,
        partial(edit_frame, input_size=(768, 512)),
        Path(__file__).with_name("config.json"),
        __doc__,
    )
