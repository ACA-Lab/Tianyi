"""Extend each RGB source to the right with the registered Krea 2 outpainting adapter."""

from pathlib import Path

import torch
from outpaint import composite, prepare_source
from PIL import Image

from tianyi.models.image_to_image import run_cli
from tianyi.models.krea2_edit import load_pipeline


@torch.inference_mode()
def edit(pipe, request, sampling):
    with Image.open(request["image"]) as image:
        scale = 512 / max(image.size)
        box = (0, 0, round(image.width * scale), round(image.height * scale))
        prepared = prepare_source(image, (sampling["width"], sampling["height"]), box)
    generated = pipe(
        prompt=request["prompt"],
        image=prepared.condition,
        reference_placements=[{"bbox_normalized": prepared.bbox_normalized}],
        generator=torch.Generator("cpu").manual_seed(request["seed"]),
        **sampling,
    ).images[0]
    output = Path(request["output"])
    output.parent.mkdir(parents=True, exist_ok=True)
    composite(generated, prepared).convert("RGB").save(output)


if __name__ == "__main__":
    run_cli(load_pipeline, edit, Path(__file__).with_name("config.json"), __doc__)
