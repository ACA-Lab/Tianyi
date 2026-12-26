"""Edit an image with Stable Diffusion 3 Medium on MetaX C500."""

from pathlib import Path

from tianyi.models.diffusers_img2img import edit_resized, load_pipeline
from tianyi.models.image_to_image import run_cli
from tianyi.models.sd3_medium_img2img import infer


def edit(pipe, request, sampling):
    edit_resized(pipe, request, {**sampling, "negative_prompt": ""}, size=(1024, 1024))


if __name__ == "__main__":
    run_cli(load_pipeline, edit, Path(infer.__file__).with_name("config.json"), __doc__)
