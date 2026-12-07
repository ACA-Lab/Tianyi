"""Generate an SD 1.5 image conditioned on a QR bitmap."""

from pathlib import Path

import torch
from diffusers import ControlNetModel, DDIMScheduler, StableDiffusionControlNetPipeline
from huggingface_hub import snapshot_download
from PIL import Image

from tianyi.models.diffusers_img2img import sample_image
from tianyi.models.image_to_image import run_cli
from tianyi.models.modelscope_files import download_files


def load_pipeline(config, *, offload_device=None):
    base = download_files(**config["base"])
    base_config = snapshot_download(**config["base_config"])
    controlnet = ControlNetModel.from_pretrained(
        **config["controlnet"], torch_dtype=torch.float16, use_safetensors=True
    )
    pipe = StableDiffusionControlNetPipeline.from_single_file(
        base / "v1-5-pruned-emaonly.safetensors",
        config=base_config,
        controlnet=controlnet,
        torch_dtype=torch.float16,
        safety_checker=None,
        local_files_only=True,
    )
    pipe.scheduler = DDIMScheduler.from_config(pipe.scheduler.config)
    offload = {"device": offload_device} if offload_device is not None else {}
    pipe.enable_model_cpu_offload(**offload)
    return pipe


def generate(pipe, request, sampling):
    with Image.open(request["image"]) as condition:
        sample_image(
            pipe, request, sampling, condition.convert("RGB"), generator_device="cpu"
        )


if __name__ == "__main__":
    run_cli(load_pipeline, generate, Path(__file__).with_name("config.json"), __doc__)
