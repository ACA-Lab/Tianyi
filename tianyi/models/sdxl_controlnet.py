"""Load the FP16 SDXL ControlNet for caption-conditioned generation."""

import json
from pathlib import Path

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
from tianyi.models.modelscope_files import download_files

BASE_CHECKPOINT = Path(__file__).with_name("sdxl_base_1_img2img") / "config.json"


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


def load_archive_pipeline(config, *, device="cuda:0"):
    checkpoint = json.loads(BASE_CHECKPOINT.read_text())["checkpoint"]
    base = download_files(**checkpoint)
    options = {"pretrained_model_name_or_path": base, "local_files_only": True}
    return load_pipeline({**config, "base": options}, device=device)


def generate_from_map(pipe, request, sampling, *, generator_device="cuda:0"):
    with Image.open(request["image"]) as control:
        image = control.convert("RGB").resize(
            (sampling["width"], sampling["height"]), Image.Resampling.LANCZOS
        )
    sample_image(pipe, request, sampling, image, generator_device=generator_device)
