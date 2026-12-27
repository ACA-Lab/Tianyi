"""Transfer the second image’s color grading to the first image with Qwen Edit 2511."""

import math
from pathlib import Path

import torch
from diffusers import QwenImageEditPlusPipeline
from PIL import Image

from tianyi.models.diffusers_img2img import sample_image
from tianyi.models.image_to_image import run_cli
from tianyi.models.qwen_edit_lora import EDIT_2511


def load_pipeline(config, *, pipeline=QwenImageEditPlusPipeline, offload=True):
    pipe = pipeline.from_pretrained(**EDIT_2511, torch_dtype=torch.bfloat16)
    if offload:
        pipe.enable_sequential_cpu_offload()
    for name, adapter in (
        ("lightning", config["lightning"]),
        ("color", config["lora"]),
    ):
        pipe.load_lora_weights(
            adapter["repo_id"],
            revision=adapter["revision"],
            weight_name=adapter["filename"],
            adapter_name=name,
        )
    pipe.set_adapters(["lightning", "color"], adapter_weights=[1.0, 1.0])
    return pipe


def read_image(path):
    with Image.open(path) as image:
        width, height = image.size
        scale = min(1328 / width, 1328 / height, 1.0)
        size = int(width * scale) // 16 * 16, int(height * scale) // 16 * 16
        if size != image.size:
            image = image.resize(size, Image.Resampling.LANCZOS)
        return image.convert("RGB")


def edit(pipe, request, sampling, *, generator_device="cuda"):
    content, reference = map(read_image, request["image"])
    ratio = content.width / content.height
    width = math.sqrt(1024**2 * ratio)
    size = {"width": round(width / 32) * 32, "height": round(width / ratio / 32) * 32}
    sample_image(
        pipe,
        request,
        {**sampling, **size},
        [content, reference],
        generator_device=generator_device,
    )


if __name__ == "__main__":
    run_cli(
        load_pipeline,
        edit,
        Path(__file__).with_name("config.json"),
        __doc__,
        image_count=2,
    )
