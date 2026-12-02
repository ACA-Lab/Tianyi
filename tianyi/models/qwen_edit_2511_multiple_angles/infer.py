"""Apply Qwen Edit 2511 Multiple Angles to an RGB image."""

from functools import partial
from pathlib import Path

from tianyi.models.image_to_image import run_cli
from tianyi.models.qwen_edit_lora import EDIT_2511, load_single
from tianyi.models.qwen_edit_lora import edit_rgb as edit

load_pipeline = partial(load_single, base=EDIT_2511)


if __name__ == "__main__":
    run_cli(load_pipeline, edit, Path(__file__).with_name("config.json"), __doc__)
