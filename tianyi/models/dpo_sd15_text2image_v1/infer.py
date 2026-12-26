"""Generate images with the Diffusion-DPO SD1.5 UNet."""

from pathlib import Path

import torch
from diffusers import PNDMScheduler, UNet2DConditionModel

from tianyi.models.stable_diffusion import load_single_file
from tianyi.models.text_to_image import download_component, run_cli


def load_pipeline(config, *, device="cuda:0", clip_directory=None):
    directory = download_component(
        config["unet"], "unet", ["config.json", "diffusion_pytorch_model.safetensors"]
    )
    unet = UNet2DConditionModel.from_pretrained(
        directory, torch_dtype=torch.float16, local_files_only=True
    )
    return load_single_file(
        config,
        device=device,
        clip_directory=clip_directory,
        scheduler_class=PNDMScheduler,
        unet=unet,
    )


if __name__ == "__main__":
    run_cli(load_pipeline, Path(__file__).with_name("config.json"), __doc__)
