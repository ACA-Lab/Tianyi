"""Generate identity-conditioned images with PhotoMaker V1."""

from pathlib import Path

import torch
from PIL import Image

from tianyi.models.image_to_image import run_cli
from tianyi.models.photomaker_sdxl import load_pipeline


def load_v1(config):
    torch.set_num_threads(4)
    return load_pipeline(config["adapter"], "v1")


@torch.inference_mode()
def generate(pipe, request, sampling):
    with Image.open(request["image"]) as source:
        reference = source.convert("RGB")
    image = pipe(
        request["prompt"],
        input_id_images=[reference],
        generator=torch.Generator("cpu").manual_seed(request["seed"]),
        **sampling,
    ).images[0]
    output = Path(request["output"])
    output.parent.mkdir(parents=True, exist_ok=True)
    image.convert("RGB").save(output)


if __name__ == "__main__":
    run_cli(load_v1, generate, Path(__file__).with_name("config.json"), __doc__)
