"""Edit a reference image with Qwen Edit 2509 Multiple Characters."""

from pathlib import Path

from tianyi.models.image_to_image import run_cli
from tianyi.models.qwen_edit_lora import edit_contained as edit
from tianyi.models.qwen_edit_lora import load_lightning as load_pipeline

if __name__ == "__main__":
    run_cli(load_pipeline, edit, Path(__file__).with_name("config.json"), __doc__)
