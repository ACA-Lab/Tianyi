"""Edit a reference image using its frozen Depth Anything V2 condition."""

from functools import partial
from pathlib import Path

from PIL import Image

from tianyi.models.diffusers_img2img import sample_image
from tianyi.models.flux2_klein.model import load_pipeline as load_klein
from tianyi.models.image_to_image import run_cli

load_pipeline = partial(load_klein, cpu_threads=4)


def edit(pipe, request, sampling):
    target = Path(request["output"])
    with Image.open(target.parent / "depth" / (target.name + ".png")) as source:
        depth = source.convert("RGB").resize((512, 512))
    with Image.open(request["image"]) as source:
        reference = source.convert("RGB").resize((512, 512))
    sample_image(pipe, request, sampling, [depth, reference], generator_device="cpu")


if __name__ == "__main__":
    run_cli(load_pipeline, edit, Path(__file__).with_name("config.json"), __doc__)
