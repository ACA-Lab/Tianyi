"""Inpaint with the Qwen Image ControlNet and a full-frame mask."""

from pathlib import Path

import torch
from diffusers import QwenImageControlNetInpaintPipeline, QwenImageControlNetModel
from PIL import Image

from tianyi.models.image_to_image import run_cli


def load_pipeline(config, *, device="cuda:0"):
    controlnet = QwenImageControlNetModel.from_pretrained(
        config["controlnet"]["repo_id"],
        revision=config["controlnet"]["revision"],
        torch_dtype=torch.bfloat16,
    )
    pipe = QwenImageControlNetInpaintPipeline.from_pretrained(
        config["base"]["repo_id"],
        revision=config["base"]["revision"],
        controlnet=controlnet,
        torch_dtype=torch.bfloat16,
    )
    if device == "cuda:0":
        pipe.enable_sequential_cpu_offload()
    else:
        pipe.to(device)
    return pipe


def edit(pipe, request, sampling, *, device="cuda:0"):
    size = sampling["width"], sampling["height"]
    with Image.open(request["image"]) as source:
        image = source.convert("RGB").resize(size, Image.Resampling.LANCZOS)
    mask = Image.new("RGB", size, "white")
    result = pipe(
        prompt=request["prompt"],
        control_image=image,
        control_mask=mask,
        generator=torch.Generator(device).manual_seed(request["seed"]),
        **sampling,
    ).images[0]
    output = Path(request["output"])
    output.parent.mkdir(parents=True, exist_ok=True)
    result.convert("RGB").save(output)


if __name__ == "__main__":
    run_cli(load_pipeline, edit, Path(__file__).with_name("config.json"), __doc__)
