"""Generate the photo background with Yahoo's dedicated inpainting pipeline."""

from pathlib import Path

import torch
from diffusers import DiffusionPipeline
from PIL import Image

from tianyi.models.image_to_image import run_cli
from tianyi.models.yahoo_photo_background.images import mask_path, prepare_image


def load_pipeline(config, *, device="cuda"):
    pipe = DiffusionPipeline.from_pretrained(
        config["repo_id"],
        revision=config["revision"],
        custom_pipeline=config["repo_id"],
        custom_revision=config["revision"],
        trust_remote_code=True,
        torch_dtype=torch.float32,
        use_safetensors=True,
    )
    return pipe.to(device)


@torch.inference_mode()
def edit(pipe, request, sampling, *, generator_device="cuda:0"):
    image = prepare_image(request["image"])
    with Image.open(mask_path(request)) as background:
        mask = background.convert("L")
    output = pipe(
        prompt=request["prompt"],
        image=image,
        mask_image=mask,
        control_image=mask,
        generator=torch.Generator(generator_device).manual_seed(request["seed"]),
        **sampling,
    ).images[0]
    path = Path(request["output"])
    path.parent.mkdir(parents=True, exist_ok=True)
    output.save(path)


if __name__ == "__main__":
    run_cli(load_pipeline, edit, Path(__file__).with_name("config.json"), __doc__)
