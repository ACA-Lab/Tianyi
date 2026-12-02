"""Generate images with Nunchaku's INT4 SDXL UNet."""

from pathlib import Path

import torch
from diffusers import StableDiffusionXLPipeline
from huggingface_hub import hf_hub_download, snapshot_download
from nunchaku.models.unets.unet_sdxl import NunchakuSDXLUNet2DConditionModel

from tianyi.models.text_to_image import run_cli


def load_pipeline(config, device="cuda:0"):
    weight = hf_hub_download(**config["unet"])
    unet = NunchakuSDXLUNet2DConditionModel.from_pretrained(weight)
    base = snapshot_download(**config["base"], allow_patterns=config["base_files"])
    pipe = StableDiffusionXLPipeline.from_pretrained(
        base,
        unet=unet,
        torch_dtype=torch.bfloat16,
        use_safetensors=True,
        local_files_only=True,
    )
    return pipe.to(device)


if __name__ == "__main__":
    run_cli(load_pipeline, Path(__file__).with_name("config.json"), __doc__)
