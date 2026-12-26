"""Sample a FLUX.1 Canny or Depth model from a prepared conditioning map."""

from pathlib import Path

import torch
from diffusers import FluxControlPipeline
from PIL import Image


def load_pipeline(config, *, offload_device=None):
    pipe = FluxControlPipeline.from_pretrained(
        config["repo_id"], revision=config["revision"], torch_dtype=torch.bfloat16
    )
    if offload_device is None:
        pipe.enable_model_cpu_offload()
    else:
        pipe.enable_model_cpu_offload(device=offload_device)
    return pipe


@torch.inference_mode()
def generate(pipe, request, sampling):
    generator = torch.Generator("cpu").manual_seed(request["seed"])
    with Image.open(request["image"]) as image:
        result = pipe(
            prompt=request["prompt"],
            control_image=image.convert("RGB"),
            generator=generator,
            **sampling,
        ).images[0]
    output = Path(request["output"])
    output.parent.mkdir(parents=True, exist_ok=True)
    result.save(output)
