"""Generate images from prompts and Canny edges with FLUX.1-dev Union Pro."""

import json
from itertools import groupby
from pathlib import Path

import cv2
import numpy as np
import torch
from diffusers import FluxControlNetModel, FluxControlNetPipeline
from PIL import Image

from tianyi.models.image_to_image import read_requests
from tianyi.models.modelscope_files import download_files


def load_pipeline(config, offload):
    bases = json.loads(
        (Path(__file__).resolve().parents[1] / "lora_bases.json").read_text()
    )
    base = download_files(**bases["flux_1_dev"]["checkpoint"])
    control = config["controlnet"]
    controlnet = FluxControlNetModel.from_pretrained(
        control["repo_id"],
        revision=control["revision"],
        torch_dtype=torch.bfloat16,
        use_safetensors=True,
    )
    pipe = FluxControlNetPipeline.from_pretrained(
        base, controlnet=controlnet, torch_dtype=torch.bfloat16, local_files_only=True
    )
    if offload == "sequential":
        pipe.enable_sequential_cpu_offload()
    else:
        pipe.enable_model_cpu_offload()
    return pipe


def canny_edges(source, size):
    pixels = np.asarray(source.convert("RGB").resize(size, Image.Resampling.BICUBIC))
    gray = cv2.cvtColor(pixels, cv2.COLOR_RGB2GRAY)
    return Image.fromarray(cv2.Canny(gray, 100, 200)).convert("RGB")


@torch.inference_mode()
def generate(pipe, request, sampling):
    with Image.open(request["image"]) as source:
        condition = canny_edges(source, (sampling["width"], sampling["height"]))
    generator = torch.Generator("cpu").manual_seed(request["seed"])
    image = pipe(
        prompt=request["prompt"],
        control_image=condition,
        generator=generator,
        **sampling,
    ).images[0]
    output = Path(request["output"])
    output.parent.mkdir(parents=True, exist_ok=True)
    image.convert("RGB").save(output)


def offload_mode(request):
    return request.get("offload", "model")


def main():
    requests = read_requests(__doc__)
    config = json.loads(Path(__file__).with_name("config.json").read_text())
    torch.set_num_threads(4)
    for mode, batch in groupby(sorted(requests, key=offload_mode), key=offload_mode):
        pipe = load_pipeline(config, mode)
        for request in batch:
            generate(pipe, request, config["sampling"])
        pipe.remove_all_hooks()
        del pipe


if __name__ == "__main__":
    main()
