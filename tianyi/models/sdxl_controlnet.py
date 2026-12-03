"""Load the FP16 SDXL ControlNet for caption-conditioned generation."""

import torch
from diffusers import (
    AutoencoderKL,
    ControlNetModel,
    DPMSolverMultistepScheduler,
    StableDiffusionXLControlNetPipeline,
)
from PIL import Image

from tianyi.models.diffusers_img2img import sample_image


def load_pipeline(config):
    torch.set_num_threads(4)
    options = {"torch_dtype": torch.float16, "use_safetensors": True}
    controlnet = ControlNetModel.from_pretrained(**config["controlnet"], **options)
    components = {"controlnet": controlnet}
    if "vae" in config:
        components["vae"] = AutoencoderKL.from_pretrained(**config["vae"], **options)
    return StableDiffusionXLControlNetPipeline.from_pretrained(
        **config["base"], **components, **options
    ).to("cuda:0")


def load_dpm_pipeline(config):
    pipe = load_pipeline(config)
    pipe.scheduler = DPMSolverMultistepScheduler.from_config(pipe.scheduler.config)
    return pipe


def generate_from_map(pipe, request, sampling):
    with Image.open(request["image"]) as control:
        image = control.convert("RGB").resize(
            (sampling["width"], sampling["height"]), Image.Resampling.LANCZOS
        )
    sample_image(pipe, request, sampling, image)
