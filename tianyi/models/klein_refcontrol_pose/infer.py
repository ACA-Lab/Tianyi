"""Transfer a skeleton pose to an identity reference with FLUX.2 Klein RefControl."""

from functools import partial
from pathlib import Path

from tianyi.models.flux2_klein.model import edit_pair, load_pipeline
from tianyi.models.image_to_image import run_cli

if __name__ == "__main__":
    run_cli(
        partial(load_pipeline, cpu_threads=4),
        partial(edit_pair, size=(512, 768)),
        Path(__file__).with_name("config.json"),
        __doc__,
        image_count=2,
    )
