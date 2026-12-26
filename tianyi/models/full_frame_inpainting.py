"""Apply an inpainting pipeline over the entire square benchmark image."""

from pathlib import Path

import torch
from diffusers import StableDiffusionInpaintPipeline
from PIL import Image


def load_sd_inpaint_fp16(config, *, device="cuda:0"):
    return StableDiffusionInpaintPipeline.from_pretrained(
        config["repo_id"],
        revision=config["revision"],
        variant="fp16",
        torch_dtype=torch.float16,
        use_safetensors=True,
        **config.get("loader_options", {}),
    ).to(device)


@torch.inference_mode()
def edit_full_frame(
    pipe, request, sampling, *, size=None, generator_device="cuda:0", mask_mode="L"
):
    with Image.open(request["image"]) as original:
        image = original.convert("RGB")
    if size is not None:
        image = image.resize((size, size))
    mask = Image.new(mask_mode, image.size, "white")
    generator = torch.Generator(generator_device).manual_seed(request["seed"])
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
