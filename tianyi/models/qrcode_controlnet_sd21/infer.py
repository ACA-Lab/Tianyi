"""Generate QR art with a single QR image as both source and condition."""

from pathlib import Path

import torch
from diffusers import (
    ControlNetModel,
    DDIMScheduler,
    StableDiffusionControlNetImg2ImgPipeline,
)
from PIL import Image

from tianyi.models.image_to_image import run_cli
from tianyi.models.modelscope_files import download_files


def build_pipeline(config):
    torch.set_num_threads(4)
    options = {"torch_dtype": torch.float16, "use_safetensors": True}
    controlnet = ControlNetModel.from_pretrained(**config["controlnet"], **options)
    pipe = StableDiffusionControlNetImg2ImgPipeline.from_pretrained(
        download_files(**config["base"]),
        controlnet=controlnet,
        local_files_only=True,
        safety_checker=None,
        **options,
    )
    pipe.scheduler = DDIMScheduler.from_config(pipe.scheduler.config)
    return pipe


def load_pipeline(config):
    pipe = build_pipeline(config)
    pipe.enable_model_cpu_offload()
    return pipe


@torch.inference_mode()
def generate(pipe, request, sampling):
    size = (sampling["width"], sampling["height"])
    with Image.open(request["image"]) as source:
        qr = source.convert("RGB").resize(size, Image.Resampling.LANCZOS)
    generator = torch.Generator("cpu").manual_seed(request["seed"])
    image = pipe(
        prompt=request["prompt"],
        image=qr,
        control_image=qr,
        generator=generator,
        **sampling,
    ).images[0]
    output = Path(request["output"])
    output.parent.mkdir(parents=True, exist_ok=True)
    image.convert("RGB").save(output)


if __name__ == "__main__":
    run_cli(load_pipeline, generate, Path(__file__).with_name("config.json"), __doc__)
