"""Relight a source photograph using the luminance map of a second capture."""

from pathlib import Path

from tianyi.models.image_to_image import run_cli
from tianyi.models.qwen_edit_lora import edit_rgb_pair, load_single

if __name__ == "__main__":
    run_cli(
        load_single,
        edit_rgb_pair,
        Path(__file__).with_name("config.json"),
        __doc__,
        image_count=2,
    )
