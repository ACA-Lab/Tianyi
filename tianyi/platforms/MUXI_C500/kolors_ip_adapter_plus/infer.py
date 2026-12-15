"""Generate an image with Kolors IP-Adapter Plus on MetaX C500."""

from functools import lru_cache
from pathlib import Path

import torch
from PIL import Image

from tianyi.models.image_to_image import run_cli
from tianyi.models.kolors_ip_adapter_plus.infer import load_pipeline


@lru_cache(maxsize=1)
def reference_image(path):
    with Image.open(path) as image:
        return image.convert("RGB")


@torch.inference_mode()
def generate(pipe, request, sampling):
    output = Path(request["output"])
    output.parent.mkdir(parents=True, exist_ok=True)
    image = pipe(
        prompt=request["prompt"],
        ip_adapter_image=[reference_image(request["image"])],
        generator=torch.Generator("cpu").manual_seed(request["seed"]),
        **sampling,
    ).images[0]
    image.convert("RGB").save(output)


if __name__ == "__main__":
    run_cli(load_pipeline, generate, Path(__file__).with_name("config.json"), __doc__)
