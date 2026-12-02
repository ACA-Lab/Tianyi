"""Load the U-Net and scheduler from a flat Diffusers checkpoint."""

import torch
from diffusers import DDPMPipeline, DDPMScheduler, UNet2DModel

from tianyi.models.text_to_image import download_component


def load_flat_pipeline(repo_id, revision):
    folder = download_component(
        {"repo_id": repo_id, "revision": revision},
        "",
        ["config.json", "scheduler_config.json", "diffusion_pytorch_model.safetensors"],
    )
    unet = UNet2DModel.from_pretrained(folder, torch_dtype=torch.float32)
    scheduler = DDPMScheduler.from_pretrained(folder)
    return DDPMPipeline(unet=unet, scheduler=scheduler).to("cuda")
