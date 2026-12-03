"""Transfer a synthetic face onto a second synthetic subject with FLUX.2 Klein 9B."""

from functools import partial
from pathlib import Path

from tianyi.models.flux2_klein.model import edit_pair, load_pipeline
from tianyi.models.image_to_image import run_cli

if __name__ == "__main__":
    run_cli(
        partial(load_pipeline, cpu_threads=4, sequential=True),
        partial(edit_pair, size=(512, 512)),
        Path(__file__).with_name("config.json"),
        __doc__,
        image_count=2,
    )
