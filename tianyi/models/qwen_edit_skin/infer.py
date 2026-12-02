"""Edit an RGB image with Qwen Edit Skin."""

from functools import partial
from pathlib import Path

from tianyi.models.image_to_image import run_cli
from tianyi.models.qwen_edit_lora import edit_rgb, load_single

load_pipeline = partial(load_single, cpu_threads=None)
edit = partial(
    edit_rgb,
    size=(512, 512),
    prompt_prefix="make the subjects skin details more prominent and natural ",
)


if __name__ == "__main__":
    run_cli(load_pipeline, edit, Path(__file__).with_name("config.json"), __doc__)
