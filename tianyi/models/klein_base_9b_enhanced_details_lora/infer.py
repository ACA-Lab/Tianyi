"""Edit an RGB fixture with FLUX.2 Klein Base 9B Enhanced Details LoRA."""

from functools import partial
from pathlib import Path

from tianyi.models.flux2_klein.model import edit, load_pipeline
from tianyi.models.image_to_image import run_cli

if __name__ == "__main__":
    run_cli(
        load_pipeline,
        partial(edit, image_list=False, generator_device="cpu"),
        Path(__file__).with_name("config.json"),
        __doc__,
    )
