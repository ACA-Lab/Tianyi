"""Edit a reference image with FLUX.2 Klein Anything to Real Characters."""

from functools import partial
from pathlib import Path

from tianyi.models.flux2_klein.model import edit as edit_klein
from tianyi.models.flux2_klein.model import load_pipeline as load_klein
from tianyi.models.image_to_image import run_cli

load_pipeline = partial(load_klein, cpu_threads=4, sequential=True)
edit = partial(edit_klein, image_list=False, generator_device="cpu")


if __name__ == "__main__":
    run_cli(load_pipeline, edit, Path(__file__).with_name("config.json"), __doc__)
