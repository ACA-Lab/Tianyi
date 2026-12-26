"""Save a Qwen-Image-Layered pipeline output as separate RGBA layers."""

import torch


@torch.inference_mode()
def decompose(pipe, sampling, image, seed, output, *, device="cuda"):
    generator = torch.Generator(device=device).manual_seed(seed)
    layers = pipe(image=image.convert("RGBA"), generator=generator, **sampling).images[
        0
    ]
    if len(layers) != sampling["layers"]:
        raise ValueError(
            f"Expected {sampling['layers']} RGBA layers, got {len(layers)}"
        )
    output.mkdir(parents=True, exist_ok=True)
    for index, layer in enumerate(layers):
        layer.convert("RGBA").save(output / f"layer_{index:02d}.png")
