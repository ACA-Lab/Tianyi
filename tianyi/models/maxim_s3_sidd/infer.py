"""Denoise RGB images with the three-stage MAXIM SIDD SavedModel."""

from pathlib import Path

from PIL import Image

from tianyi.models.image_to_image import run_cli
from tianyi.models.maxim import load_saved_model, restore_image


def load_model(config):
    return load_saved_model(config["snapshot"])


def denoise(model, request, sampling):
    with Image.open(request["image"]) as source:
        image = source.convert("RGB").resize((sampling["width"], sampling["height"]))
    output = Path(request["output"])
    output.parent.mkdir(parents=True, exist_ok=True)
    restore_image(model, image).save(output)


if __name__ == "__main__":
    run_cli(
        load_model,
        denoise,
        Path(__file__).with_name("config.json"),
        __doc__,
        prompt_required=False,
    )
