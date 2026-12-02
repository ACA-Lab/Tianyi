"""Apply Qwen Edit 2511 Extract Outfit to an RGB image."""

from functools import partial
from pathlib import Path

from tianyi.models.image_to_image import run_cli
from tianyi.models.qwen_edit_lora import EDIT_2511, edit_rgb, load_single

load_pipeline = partial(load_single, base=EDIT_2511, cpu_threads=None)
edit = partial(
    edit_rgb, prompt_prefix="Extract the clothing and create a flat mockup. "
)


if __name__ == "__main__":
    run_cli(load_pipeline, edit, Path(__file__).with_name("config.json"), __doc__)
