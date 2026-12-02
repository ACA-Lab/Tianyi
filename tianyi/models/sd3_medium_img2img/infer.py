"""Edit a source image with Stable Diffusion 3 Medium."""

from functools import partial
from pathlib import Path

from tianyi.models.diffusers_img2img import edit_resized, load_pipeline
from tianyi.models.image_to_image import run_cli

if __name__ == "__main__":
    run_cli(
        load_pipeline,
        partial(edit_resized, size=(1024, 1024)),
        Path(__file__).with_name("config.json"),
        __doc__,
    )
