"""Edit one RGB source with the Qwen-Image-Edit-2511-4bit checkpoint."""

from pathlib import Path

from tianyi.models.image_to_image import run_cli
from tianyi.models.ovedrive_qwen_edit_2509_nf4.model import load_pipeline
from tianyi.models.qwen_edit_lora import edit_rgb

if __name__ == "__main__":
    run_cli(load_pipeline, edit_rgb, Path(__file__).with_name("config.json"), __doc__)
