"""Restore an all-in-focus photograph using Genfocus K=0 and the deblurNet adapter."""

import json
from pathlib import Path

import torch
from diffusers import FluxPipeline
from Genfocus.pipeline.flux import Condition, generate, seed_everything
from huggingface_hub import hf_hub_download
from PIL import Image

from tianyi.models.image_to_image import run_cli
from tianyi.models.modelscope_files import download_files


def load_pipeline(config, *, device="cuda"):
    torch.set_num_threads(8)
    bases = json.loads(
        Path(__file__).parents[1].joinpath("lora_bases.json").read_text()
    )
    base = download_files(**bases[config["base"]]["checkpoint"])
    pipe = FluxPipeline.from_pretrained(
        base, torch_dtype=torch.bfloat16, local_files_only=True
    )
    weights = Path(hf_hub_download(**config["lora"]))
    pipe.load_lora_weights(
        str(weights.parent), weight_name=weights.name, adapter_name="deblurring"
    )
    pipe.set_adapters(["deblurring"])
    return pipe.to(device)


def edit(pipe, request, sampling, *, set_seed=seed_everything):
    with Image.open(request["image"]) as source:
        image = source.convert("RGB")
    set_seed(request["seed"])
    result = generate(
        pipe,
        height=image.height,
        width=image.width,
        prompt=request["prompt"],
        conditions=[Condition(image, "deblurring", [0, 0], 1.0)],
        **sampling,
        generator=None,
        NO_TILED_DENOISE=min(image.size) < 512,
    )
    output = Path(request["output"])
    output.parent.mkdir(parents=True, exist_ok=True)
    result.images[0].save(output)


if __name__ == "__main__":
    run_cli(load_pipeline, edit, Path(__file__).with_name("config.json"), __doc__)
