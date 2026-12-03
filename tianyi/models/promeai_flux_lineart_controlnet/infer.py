"""Generate FLUX images from white-on-black line maps and captions."""

from pathlib import Path

import torch
from PIL import Image

from tianyi.models.flux_controlnet import load_controlnet, load_pipeline
from tianyi.models.image_to_image import run_cli


def load_model(config):
    torch.set_num_threads(4)
    return load_pipeline(load_controlnet(config["controlnet"]))


@torch.inference_mode()
def generate(pipe, request, sampling):
    with Image.open(request["image"]) as condition:
        image = condition.convert("RGB")
    generator = torch.Generator("cpu").manual_seed(request["seed"])
    generated = pipe(
        prompt=request["prompt"],
        control_image=image,
        width=image.width,
        height=image.height,
        generator=generator,
        **sampling,
    ).images[0]
    path = Path(request["output"])
    path.parent.mkdir(parents=True, exist_ok=True)
    generated.save(path)


if __name__ == "__main__":
    run_cli(load_model, generate, Path(__file__).with_name("config.json"), __doc__)
