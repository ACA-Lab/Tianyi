"""Generate images with DeciDiffusion v1.0."""

from pathlib import Path

import torch
from deci_v1 import FlexibleUNet2DConditionModel
from diffusers import DDIMScheduler
from huggingface_hub import hf_hub_download
from safetensors.torch import load_file

from tianyi.models.stable_diffusion import load_pipeline as load_sd_pipeline
from tianyi.models.text_to_image import run_cli


def load_pipeline(config, *, device="cuda:0"):
    weights = hf_hub_download(
        **config["checkpoint"],
        filename="flexible_unet/diffusion_pytorch_model.safetensors",
    )
    unet = FlexibleUNet2DConditionModel()
    unet.load_state_dict(load_file(weights))
    return load_sd_pipeline(
        config,
        device=device,
        upcast_vae=True,
        unet=unet.to(dtype=torch.float16),
        scheduler=DDIMScheduler.from_config(config["scheduler"]),
    )


if __name__ == "__main__":
    run_cli(load_pipeline, Path(__file__).with_name("config.json"), __doc__)
