"""Apply the style of the second image to the first image with Qwen Edit 2511."""

from functools import partial
from pathlib import Path

from tianyi.models.image_to_image import run_cli
from tianyi.models.qwen_edit_lora import EDIT_2511, edit_rgb_pair, load_single

if __name__ == "__main__":
    run_cli(
        partial(load_single, base=EDIT_2511, cpu_threads=None),
        edit_rgb_pair,
        Path(__file__).with_name("config.json"),
        __doc__,
        image_count=2,
    )
