"""Generate images with Waifu Diffusion XL Aesthetic 0.9."""

from pathlib import Path

import torch
from diffusers import StableDiffusionXLPipeline, UNet2DConditionModel
from huggingface_hub import snapshot_download

from tianyi.models.text_to_image import run_cli


def load_pipeline(config, device="cuda:0"):
    unet_root = snapshot_download(**config["unet"])
    base = snapshot_download(**config["base"])
    options = {
        "variant": "fp16",
        "torch_dtype": torch.float16,
        "local_files_only": True,
        "use_safetensors": True,
    }
    unet = UNet2DConditionModel.from_pretrained(
        unet_root, subfolder="unet", upcast_attention=None, **options
    )
    pipe = StableDiffusionXLPipeline.from_pretrained(base, unet=unet, **options)
    return pipe.to(device)


if __name__ == "__main__":
    run_cli(load_pipeline, Path(__file__).with_name("config.json"), __doc__)
