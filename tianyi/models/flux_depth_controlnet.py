"""Load the scored FLUX.1-dev base and generate an image from a DPT depth map."""

import json
from pathlib import Path

import torch
from diffusers import FluxControlNetPipeline
from PIL import Image

from tianyi.models.midas_depth import MidasDepth
from tianyi.models.modelscope_files import download_files


def load_pipeline(config, controlnet):
    torch.set_num_threads(4)
    bases = json.loads(Path(__file__).with_name("lora_bases.json").read_text())
    base = download_files(**bases["flux_1_dev"]["checkpoint"])
    pipe = FluxControlNetPipeline.from_pretrained(
        base, controlnet=controlnet, torch_dtype=torch.bfloat16, local_files_only=True
    )
    pipe.enable_model_cpu_offload()
    return pipe, MidasDepth(config["depth_estimator"])


@torch.inference_mode()
def generate(components, request, sampling):
    pipe, estimate = components
    with Image.open(request["image"]) as source:
        depth = estimate(source.convert("RGB"))
    generator = torch.Generator("cuda:0").manual_seed(request["seed"])
    image = pipe(
        prompt=request["prompt"],
        control_image=depth,
        generator=generator,
        **sampling,
    ).images[0]
    output = Path(request["output"])
    output.parent.mkdir(parents=True, exist_ok=True)
    image.convert("RGB").save(output)
