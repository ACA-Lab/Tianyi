"""Edit an RGB source with Texture2Albedo v2."""

from pathlib import Path

import torch
from PIL import Image

from tianyi.models.flux2_klein.model import load_pipeline
from tianyi.models.image_to_image import run_cli


@torch.inference_mode()
def edit(pipe, request, sampling):
    with Image.open(request["image"]) as source:
        source_size = source.size
        image = source.convert("RGB").resize((1024, 1024))
    result = pipe(
        image=image,
        prompt=request["prompt"],
        generator=torch.Generator("cpu").manual_seed(request["seed"]),
        **sampling,
    )
    output = Path(request["output"])
    output.parent.mkdir(parents=True, exist_ok=True)
    result.images[0].resize(source_size).save(output)


if __name__ == "__main__":
    run_cli(load_pipeline, edit, Path(__file__).with_name("config.json"), __doc__)
