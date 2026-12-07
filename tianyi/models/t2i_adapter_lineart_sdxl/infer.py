"""Generate images from line maps with the TencentARC SDXL T2I Adapter."""

from pathlib import Path

from diffusers import EulerAncestralDiscreteScheduler
from PIL import Image

from tianyi.models.diffusers_img2img import sample_image
from tianyi.models.image_to_image import run_cli
from tianyi.models.sdxl_base import download_base
from tianyi.models.sdxl_t2i_adapter import load_pipeline


def load_adapter(config, device="cuda:0"):
    base = {"pretrained_model_name_or_path": download_base(), "local_files_only": True}
    pipe = load_pipeline({"base": base, "adapter": config["adapter"]}, device=device)
    pipe.scheduler = EulerAncestralDiscreteScheduler.from_config(pipe.scheduler.config)
    pipe.enable_vae_slicing()
    return pipe


def generate(pipe, request, sampling):
    with Image.open(request["image"]) as condition:
        sample_image(
            pipe,
            request,
            sampling,
            condition.convert("RGB"),
            generator_device=pipe.device,
        )


if __name__ == "__main__":
    run_cli(load_adapter, generate, Path(__file__).with_name("config.json"), __doc__)
