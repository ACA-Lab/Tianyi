"""Restore an image with the original InstantIR SDXL pipeline."""

from pathlib import Path

import torch
from diffusers import DDPMScheduler
from huggingface_hub import snapshot_download
from infer import resize_img
from module.ip_adapter.utils import load_adapter_to_pipe
from PIL import Image
from pipelines.sdxl_instantir import InstantIRPipeline
from schedulers.lcm_single_step_scheduler import LCMSingleStepScheduler

from tianyi.models.diffusers_img2img import sample_image
from tianyi.models.image_to_image import run_cli
from tianyi.models.modelscope_files import download_files


def load_pipeline(config, *, device="cuda:0"):
    torch.set_num_threads(8)
    base = download_files(**config["base"])
    vision_encoder = snapshot_download(**config["vision_encoder"])
    weights = Path(snapshot_download(**config["instantir"])) / "models"
    pipe = InstantIRPipeline.from_pretrained(
        base, torch_dtype=torch.float16, local_files_only=True
    )
    load_adapter_to_pipe(pipe, str(weights / "adapter.pt"), vision_encoder)
    pipe.prepare_previewers(str(weights))
    pipe.to(device=device, dtype=torch.float16)
    pipe.scheduler = DDPMScheduler.from_pretrained(
        base, subfolder="scheduler", local_files_only=True
    )
    pipe.aggregator.load_state_dict(
        torch.load(weights / "aggregator.pt", map_location="cpu", weights_only=True)
    )
    pipe.aggregator.to(device=device, dtype=torch.float16)
    return pipe


def edit(pipe, request, sampling, *, generator_device="cuda:0"):
    with Image.open(request["image"]) as source:
        image, _ = resize_img(source.convert("RGB"))
    preview = LCMSingleStepScheduler.from_config(pipe.scheduler.config)
    # The conditioning VAE samples from the device's default generator.
    torch.get_device_module(generator_device).manual_seed(request["seed"])
    sample_image(
        pipe,
        request,
        {**sampling, "previewer_scheduler": preview},
        [image],
        generator_device=generator_device,
    )


if __name__ == "__main__":
    run_cli(load_pipeline, edit, Path(__file__).with_name("config.json"), __doc__)
