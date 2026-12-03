"""Edit the right half of a diptych with the ICEdit mixture-of-experts adapter."""

from pathlib import Path

from tianyi.models.icedit_normal_lora.infer import edit, load_pipeline
from tianyi.models.image_to_image import run_cli

if __name__ == "__main__":
    run_cli(load_pipeline, edit, Path(__file__).with_name("config.json"), __doc__)
