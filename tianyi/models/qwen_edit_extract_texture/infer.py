"""Extract a requested texture from an object with Qwen Image Edit 2509."""

from functools import partial
from pathlib import Path

from tianyi.models.image_to_image import run_cli
from tianyi.models.qwen_edit_lora import edit_rgb, load_single

if __name__ == "__main__":
    run_cli(
        partial(load_single, cpu_threads=None),
        partial(edit_rgb, image_list=True),
        Path(__file__).with_name("config.json"),
        __doc__,
    )
