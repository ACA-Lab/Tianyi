"""Generate images with NAI Anime v1 Full."""

from pathlib import Path

import torch
from diffusers import (
    AutoencoderKL,
    DDIMScheduler,
    StableDiffusionPipeline,
    UNet2DConditionModel,
)
from transformers import CLIPTextModel, CLIPTokenizer

from tianyi.models.modelscope_files import download_files
from tianyi.models.text_to_image import download_component, run_cli


def load_pipeline(config):
    torch.set_num_threads(4)
    unet_path = download_component(
        config["checkpoint"],
        "unet",
        ["config.json", "diffusion_pytorch_model.safetensors"],
    )
    vae_path = download_component(
        config["checkpoint"],
        "vae",
        ["config.json", "diffusion_pytorch_model.safetensors"],
    )
    base = download_files(**config["base"])
    return StableDiffusionPipeline(
        unet=UNet2DConditionModel.from_pretrained(
            unet_path, torch_dtype=torch.float16, local_files_only=True
        ),
        vae=AutoencoderKL.from_pretrained(
            vae_path, torch_dtype=torch.float16, local_files_only=True
        ),
        text_encoder=CLIPTextModel.from_pretrained(
            base / "text_encoder", torch_dtype=torch.float16, local_files_only=True
        ),
        tokenizer=CLIPTokenizer.from_pretrained(
            base / "tokenizer", local_files_only=True
        ),
        scheduler=DDIMScheduler.from_config(config["scheduler"]),
        safety_checker=None,
        feature_extractor=None,
        requires_safety_checker=False,
    ).to("cuda:0")


if __name__ == "__main__":
    run_cli(load_pipeline, Path(__file__).with_name("config.json"), __doc__)
