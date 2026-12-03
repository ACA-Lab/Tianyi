"""Edit a 512 × 512 image with the ThisPerson adapter for Qwen Image Edit 2509."""

from functools import partial
from pathlib import Path

from tianyi.models.image_to_image import run_cli
from tianyi.models.qwen_edit_lora import edit_rgb, load_single

if __name__ == "__main__":
    run_cli(
        load_single,
        partial(edit_rgb, size=(512, 512)),
        Path(__file__).with_name("config.json"),
        __doc__,
    )
