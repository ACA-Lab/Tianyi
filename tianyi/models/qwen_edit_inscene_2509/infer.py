"""Edit an RGB image with FlyMyAI Qwen Edit 2509 InScene."""

from functools import partial
from pathlib import Path

from tianyi.models.image_to_image import run_cli
from tianyi.models.qwen_edit_lora import edit_contained
from tianyi.models.qwen_edit_lora import load_single as load_pipeline

edit = partial(edit_contained, size=(768, 768))


if __name__ == "__main__":
    run_cli(load_pipeline, edit, Path(__file__).with_name("config.json"), __doc__)
