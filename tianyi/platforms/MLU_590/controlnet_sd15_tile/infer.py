"""Restore detail with SD 1.5 Tile ControlNet on MLU590."""

import json
from pathlib import Path

import torch
import torch_mlu  # noqa: F401
from diffusers import (
    ControlNetModel,
    PNDMScheduler,
    StableDiffusionControlNetImg2ImgPipeline,
)
from PIL import Image

from tianyi.models.diffusers_img2img import sample_image
from tianyi.models.image_to_image import run_cli
from tianyi.models.modelscope_files import download_files


def load_pipeline(config):
    torch.set_float32_matmul_precision("highest")
    assets = json.loads(Path(__file__).with_name("config.json").read_text())
    base = download_files(**assets["base"])
    control = ControlNetModel.from_pretrained(
        **config["control"], torch_dtype=torch.float16, use_safetensors=False
    )
    return StableDiffusionControlNetImg2ImgPipeline.from_pretrained(
        base,
        controlnet=control,
        scheduler=PNDMScheduler(**assets["scheduler"]),
        torch_dtype=torch.float16,
        use_safetensors=True,
        safety_checker=None,
        feature_extractor=None,
        requires_safety_checker=False,
        local_files_only=True,
    ).to("mlu:0")


def resize_condition(source):
    image = source.convert("RGB")
    scale = 1024 / min(image.size)
    size = tuple(round(side * scale / 64) * 64 for side in image.size)
    return image.resize(size, Image.Resampling.LANCZOS)


def edit(pipe, request, sampling):
    with Image.open(request["image"]) as source:
        image = resize_condition(source)
    controls = {
        **sampling,
        "width": image.width,
        "height": image.height,
        "control_image": image,
    }
    with torch.inference_mode():
        sample_image(pipe, request, controls, image, generator_device="cpu")


if __name__ == "__main__":
    models = Path(__file__).resolve().parents[3] / "models"
    run_cli(load_pipeline, edit, models / "controlnet_sd15_tile/config.json", __doc__)
