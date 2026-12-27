"""Generate a Stable Diffusion image from a colored SAM segmentation map."""

import json
from pathlib import Path

import torch
from diffusers import ControlNetModel, StableDiffusionControlNetPipeline
from huggingface_hub import snapshot_download
from PIL import Image

from tianyi.models.diffusers_img2img import sample_image
from tianyi.models.image_to_image import run_cli


def load_pipeline(config, *, device="cuda:0"):
    metadata = Path(__file__).resolve().parents[1] / "sd15_controlnet/base.json"
    base = json.loads(metadata.read_text())["config"]
    base["allow_patterns"] += [
        "feature_extractor/preprocessor_config.json",
        "text_encoder/model.safetensors",
        "unet/diffusion_pytorch_model.safetensors",
        "vae/diffusion_pytorch_model.safetensors",
    ]
    checkpoint = snapshot_download(**base)
    controlnet = ControlNetModel.from_pretrained(
        **config["controlnet"], use_safetensors=False, torch_dtype=torch.float32
    )
    pipe = StableDiffusionControlNetPipeline.from_pretrained(
        checkpoint,
        controlnet=controlnet,
        torch_dtype=torch.float32,
        safety_checker=None,
        requires_safety_checker=False,
        use_safetensors=True,
        local_files_only=True,
    ).to(device)
    pipe.vae.enable_slicing()
    pipe.vae.enable_tiling()
    return pipe


def generate(pipe, request, sampling, *, generator_device="cuda:0"):
    with Image.open(request["image"]) as segmentation:
        sample_image(
            pipe,
            request,
            sampling,
            segmentation.convert("RGB"),
            generator_device=generator_device,
        )


if __name__ == "__main__":
    run_cli(load_pipeline, generate, Path(__file__).with_name("config.json"), __doc__)
