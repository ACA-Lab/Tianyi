"""Generate images from a prompt and Canny edges extracted from a reference."""

from pathlib import Path

import cv2
import numpy as np
import torch
from diffusers import ControlNetModel, StableDiffusionXLControlNetPipeline
from PIL import Image

from tianyi.models.image_to_image import run_cli
from tianyi.models.modelscope_files import download_files


def load_pipeline(config, *, offload_device=None):
    controlnet = ControlNetModel.from_pretrained(
        **config["controlnet"], torch_dtype=torch.float16, variant="fp16"
    )
    base = download_files(**config["base"])
    pipe = StableDiffusionXLControlNetPipeline.from_pretrained(
        base, controlnet=controlnet, torch_dtype=torch.float16
    )
    offload_args = {"device": offload_device} if offload_device is not None else {}
    pipe.enable_model_cpu_offload(**offload_args)
    return pipe


def canny_condition(image):
    scale = 768 / min(image.size)
    size = tuple(max(8, round(side * scale / 8) * 8) for side in image.size)
    resized = image.resize(size, Image.Resampling.LANCZOS)
    return Image.fromarray(cv2.Canny(np.asarray(resized), 100, 200)).convert("RGB")


def generate(pipe, request, sampling):
    with Image.open(request["image"]) as reference:
        condition = canny_condition(reference.convert("RGB"))
    generator = torch.Generator(device="cpu").manual_seed(request["seed"])
    with torch.inference_mode():
        result = pipe(
            prompt=request["prompt"], image=condition, generator=generator, **sampling
        ).images[0]
    output = Path(request["output"])
    output.parent.mkdir(parents=True, exist_ok=True)
    result.save(output)


if __name__ == "__main__":
    run_cli(load_pipeline, generate, Path(__file__).with_name("config.json"), __doc__)
