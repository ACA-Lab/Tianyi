"""Generate images with Wuli Qwen-Image-2512 Turbo 4-step."""

from pathlib import Path

from tianyi.models.qwen_image_lora import load_wuli_pipeline
from tianyi.models.text_to_image import run_cli

if __name__ == "__main__":
    run_cli(load_wuli_pipeline, Path(__file__).with_name("config.json"), __doc__)
