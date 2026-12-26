"""Load the scored FLUX.1-dev base and generate an image from a DPT depth map."""

from pathlib import Path

import torch
from PIL import Image

from tianyi.models.flux_controlnet import load_pipeline as load_controlnet_pipeline
from tianyi.models.midas_depth import MidasDepth


def load_pipeline(config, controlnet, **depth_options):
    torch.set_num_threads(4)
    pipe = load_controlnet_pipeline(controlnet)
    return pipe, MidasDepth(config["depth_estimator"], **depth_options)


@torch.inference_mode()
def generate(components, request, sampling, *, device="cuda:0"):
    pipe, estimate = components
    if "depth_map" in request:
        with Image.open(request["depth_map"]) as source:
            depth = source.convert("RGB")
    else:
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
