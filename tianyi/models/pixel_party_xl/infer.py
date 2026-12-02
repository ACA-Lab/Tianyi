"""Generate images with the Pixel Party XL UNet."""

from pathlib import Path

import torch
from diffusers import StableDiffusionXLPipeline, UNet2DConditionModel
from huggingface_hub import snapshot_download

from tianyi.models.text_to_image import run_cli


def load_pipeline(config, device="cuda:0"):
    unet_dir = snapshot_download(
        **config["unet"],
        allow_patterns=["config.json", "diffusion_pytorch_model.safetensors"],
    )
    base = snapshot_download(**config["base"], allow_patterns=config["base_files"])
    options = {
        "torch_dtype": torch.float16,
        "local_files_only": True,
        "use_safetensors": True,
    }
    unet = UNet2DConditionModel.from_pretrained(unet_dir, **options)
    pipe = StableDiffusionXLPipeline.from_pretrained(
        base, unet=unet, variant="fp16", **options
    )
    return pipe.to(device)


if __name__ == "__main__":
    run_cli(load_pipeline, Path(__file__).with_name("config.json"), __doc__)
