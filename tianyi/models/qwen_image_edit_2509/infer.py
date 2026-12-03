"""Edit one RGB reference with Qwen-Image-Edit-2509."""

from pathlib import Path

from tianyi.models.image_to_image import run_cli
from tianyi.models.qwen_image_edit_2511.infer import edit, load_pipeline

if __name__ == "__main__":
    run_cli(load_pipeline, edit, Path(__file__).with_name("config.json"), __doc__)
