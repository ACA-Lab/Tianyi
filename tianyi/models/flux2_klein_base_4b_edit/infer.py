"""Edit an RGB image with FLUX.2 Klein Base 4B."""

import os
from functools import partial
from pathlib import Path

from tianyi.models.flux2_klein.model import edit, load_pipeline
from tianyi.models.image_to_image import run_cli

if __name__ == "__main__":
    load = partial(load_pipeline, device=os.getenv("TIANYI_FLUX2_DEVICE") or None)
    run_cli(load, edit, Path(__file__).with_name("config.json"), __doc__)
