"""Edit the right half of an ICEdit diptych using the normal LoRA on FLUX.1 Fill."""

from pathlib import Path

import torch
from diffusers import FluxFillPipeline
from PIL import Image

from tianyi.models.image_to_image import run_cli
from tianyi.models.kontext_dev.model import apply_lora


def load_pipeline(config, device="cuda", *, source=None):
    options = {}
    if source is None:
        source = config["repo_id"]
        options["revision"] = config["revision"]
    pipe = FluxFillPipeline.from_pretrained(
        source, torch_dtype=torch.bfloat16, **options
    )
    apply_lora(pipe, config["lora"])
    pipe.enable_model_cpu_offload(device=device)
    return pipe


@torch.inference_mode()
def edit(pipe, request, sampling):
    with Image.open(request["image"]) as source:
        image = source.convert("RGB")
    width, height = image.size
    if width != 512:
        height = int(height * (512 / width)) // 8 * 8
        width = 512
        image = image.resize((width, height))

    canvas = Image.new("RGB", (width * 2, height))
    canvas.paste(image, (0, 0))
    canvas.paste(image, (width, 0))
    right_half = (width, 0, width * 2, height)
    mask = Image.new("L", canvas.size)
    mask.paste(255, right_half)
    prompt = (
        "A diptych with two side-by-side images of the same scene. On the right, "
        "the scene is exactly the same as on the left but " + request["prompt"]
    )
    result = pipe(
        prompt=prompt,
        image=canvas,
        mask_image=mask,
        height=height,
        width=width * 2,
        generator=torch.Generator("cpu").manual_seed(request["seed"]),
        **sampling,
    )
    output = Path(request["output"])
    output.parent.mkdir(parents=True, exist_ok=True)
    result.images[0].crop(right_half).save(output)


if __name__ == "__main__":
    run_cli(load_pipeline, edit, Path(__file__).with_name("config.json"), __doc__)
