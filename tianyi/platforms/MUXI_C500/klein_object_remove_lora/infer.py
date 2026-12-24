"""Remove an object with FLUX.2 Klein 4B Base and the fal LoRA on MetaX C500."""

from pathlib import Path

from tianyi.models.flux2_klein.lora import edit
from tianyi.models.flux2_klein.model import load_pipeline
from tianyi.models.image_to_image import run_cli


def load_model(config):
    return load_pipeline(config, device="cuda:0"), config["prompt_prefix"]


if __name__ == "__main__":
    run_cli(load_model, edit, Path(__file__).with_name("config.json"), __doc__)
