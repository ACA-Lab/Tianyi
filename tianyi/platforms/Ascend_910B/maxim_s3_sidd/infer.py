"""Denoise RGB images with the three-stage MAXIM SIDD checkpoint on Ascend 910B."""

from pathlib import Path

from PIL import Image

from tianyi.models.image_to_image import run_cli
from tianyi.platforms.Ascend_910B.maxim.restore import load, restore


def denoise(model, request, sampling):
    with Image.open(request["image"]) as source:
        image = source.convert("RGB").resize((sampling["width"], sampling["height"]))
    output = Path(request["output"])
    output.parent.mkdir(parents=True, exist_ok=True)
    restore(model, image).save(output)


if __name__ == "__main__":
    run_cli(
        load,
        denoise,
        Path(__file__).resolve().parents[3] / "models/maxim_s3_sidd/config.json",
        __doc__,
        prompt_required=False,
    )
