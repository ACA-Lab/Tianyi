"""Run the BrushEdit interactive pipeline with an optional edit mask."""

from pathlib import Path

import numpy as np
import torch
from app.src.brushedit_all_in_one_pipeline import BrushEdit_Pipeline
from diffusers import (
    BrushNetModel,
    StableDiffusionBrushNetPipeline,
    UniPCMultistepScheduler,
)
from huggingface_hub import snapshot_download
from PIL import Image

from tianyi.models.image_to_image import run_cli


def load_pipeline(config, *, device="cuda"):
    root = Path(snapshot_download(**config["checkpoint"]))
    brushnet = BrushNetModel.from_pretrained(
        root / "brushnetX", torch_dtype=torch.float16
    )
    pipe = StableDiffusionBrushNetPipeline.from_pretrained(
        root / "base_model/dreamshaper_8",
        brushnet=brushnet,
        torch_dtype=torch.float16,
        low_cpu_mem_usage=False,
    )
    pipe.scheduler = UniPCMultistepScheduler.from_config(pipe.scheduler.config)
    pipe.enable_model_cpu_offload(device=device)
    return pipe


@torch.inference_mode()
def edit(pipe, request, sampling, *, device="cuda"):
    with Image.open(request["image"]) as image:
        original = np.array(image.convert("RGB"))
    height, width = original.shape[:2]
    if mask_path := request.get("mask"):
        with Image.open(mask_path) as image:
            mask = np.array(image.convert("L"))
        if mask.shape != (height, width):
            raise ValueError("The edit mask must match the source image size")
    else:
        mask = np.full((height, width), 255, dtype=np.uint8)

    generator = torch.Generator(device).manual_seed(request["seed"])
    with torch.autocast(device, dtype=torch.float16):
        images, _, _, _ = BrushEdit_Pipeline(
            pipe, request["prompt"], mask, original, generator, **sampling
        )
    output = Path(request["output"])
    output.parent.mkdir(parents=True, exist_ok=True)
    images[0].convert("RGB").save(output)


if __name__ == "__main__":
    run_cli(load_pipeline, edit, Path(__file__).with_name("config.json"), __doc__)
