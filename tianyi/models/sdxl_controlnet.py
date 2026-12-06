"""Load the FP16 SDXL ControlNet for caption-conditioned generation."""

import torch
from diffusers import (
    AutoencoderKL,
    ControlNetModel,
    DPMSolverMultistepScheduler,
    StableDiffusionXLControlNetPipeline,
)
from PIL import Image

from tianyi.models.autoencoder import Float32Decoder
from tianyi.models.diffusers_img2img import sample_image


def load_pipeline(config, *, upcast_vae=False, device="cuda:0"):
    torch.set_num_threads(4)
    options = {"torch_dtype": torch.float16, "use_safetensors": True}
    controlnet = ControlNetModel.from_pretrained(**{**options, **config["controlnet"]})
    components = {"controlnet": controlnet}
    if upcast_vae:
        vae_options = {**config["base"], "subfolder": "vae"}
        vae = Float32Decoder.from_pretrained(
            **config.get("vae", vae_options), **options
        ).float()
        vae.register_to_config(force_upcast=False)
        components["vae"] = vae
    elif "vae" in config:
        components["vae"] = AutoencoderKL.from_pretrained(**config["vae"], **options)
    return StableDiffusionXLControlNetPipeline.from_pretrained(
        **config["base"], **components, **options
    ).to(device)


def load_dpm_pipeline(config, *, device="cuda:0"):
    pipe = load_pipeline(config, device=device)
    pipe.scheduler = DPMSolverMultistepScheduler.from_config(pipe.scheduler.config)
    return pipe


def generate_from_map(pipe, request, sampling, *, generator_device="cuda:0"):
    with Image.open(request["image"]) as control:
        image = control.convert("RGB").resize(
            (sampling["width"], sampling["height"]), Image.Resampling.LANCZOS
        )
    sample_image(pipe, request, sampling, image, generator_device=generator_device)
