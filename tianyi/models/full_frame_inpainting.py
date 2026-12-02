"""Apply an inpainting pipeline over the entire square benchmark image."""

from pathlib import Path

import torch
from PIL import Image


@torch.inference_mode()
def edit_full_frame(pipe, request, sampling, *, size):
    with Image.open(request["image"]) as original:
        image = original.convert("RGB").resize((size, size))
    mask = Image.new("L", image.size, 255)
    generator = torch.Generator("cuda:0").manual_seed(request["seed"])
    result = pipe(
        prompt=request["prompt"],
        image=image,
        mask_image=mask,
        generator=generator,
        **sampling,
    ).images[0]
    output = Path(request["output"])
    output.parent.mkdir(parents=True, exist_ok=True)
    result.save(output)
