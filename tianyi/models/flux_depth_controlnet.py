"""Load the scored FLUX.1-dev base and generate an image from a DPT depth map."""

from pathlib import Path

import torch
from PIL import Image

from tianyi.models.flux_controlnet import load_pipeline as load_controlnet_pipeline
from tianyi.models.midas_depth import MidasDepth


def load_pipeline(config, controlnet):
    torch.set_num_threads(4)
    return load_controlnet_pipeline(controlnet), MidasDepth(config["depth_estimator"])


@torch.inference_mode()
def generate(components, request, sampling, *, device="cuda:0"):
    pipe, estimate = components
    with Image.open(request["image"]) as source:
        depth = estimate(source.convert("RGB"))
    generator = torch.Generator(device).manual_seed(request["seed"])
    image = pipe(
        prompt=request["prompt"],
        control_image=depth,
        generator=generator,
        **sampling,
    ).images[0]
    output = Path(request["output"])
    output.parent.mkdir(parents=True, exist_ok=True)
    image.convert("RGB").save(output)
