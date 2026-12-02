"""Edit an RGB image with Qwen Edit 2509 Flat Log Color."""

from functools import partial
from pathlib import Path

from tianyi.models.image_to_image import run_cli
from tianyi.models.qwen_edit_lora import edit_rgb
from tianyi.models.qwen_edit_lora import load_single as load_pipeline

edit = partial(
    edit_rgb,
    size=(512, 512),
    prompt_prefix="flatcolor Desaturate the image and lower the contrast to create a flat, ungraded look similar to a camera's log profile. Preserve details in the highlights and shadows. ",
)


if __name__ == "__main__":
    run_cli(load_pipeline, edit, Path(__file__).with_name("config.json"), __doc__)
