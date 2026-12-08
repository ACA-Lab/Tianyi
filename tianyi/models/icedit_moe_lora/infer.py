"""Edit the right half of a diptych with the ICEdit mixture-of-experts adapter."""

from pathlib import Path

from tianyi.models.icedit_normal_lora.infer import edit
from tianyi.models.icedit_normal_lora.infer import load_pipeline as load_fill_pipeline
from tianyi.models.image_to_image import run_cli
from tianyi.models.modelscope_files import download_files


def load_pipeline(config, device="cuda"):
    source = download_files(**config["base"])
    return load_fill_pipeline(config, device, source=source)


if __name__ == "__main__":
    run_cli(load_pipeline, edit, Path(__file__).with_name("config.json"), __doc__)
