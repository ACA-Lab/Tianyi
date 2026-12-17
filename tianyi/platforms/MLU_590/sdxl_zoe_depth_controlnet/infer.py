"""Generate an image with SargeZT's SDXL ZoeDepth ControlNet on MLU590."""

from pathlib import Path

import torch

from tianyi.models.image_to_image import run_cli
from tianyi.platforms.MLU_590.sd15_diffusers import prepare_runtime
from tianyi.platforms.MLU_590.synthetic_depth import generate


def load_pipeline(config):
    prepare_runtime()
    from diffusers import ControlNetModel, StableDiffusionXLControlNetPipeline

    from tianyi.models.sdxl_base import download_base

    controlnet = ControlNetModel.from_pretrained(
        **config["controlnet"], torch_dtype=torch.float32, use_safetensors=True
    )
    pipe = StableDiffusionXLControlNetPipeline.from_pretrained(
        download_base(),
        controlnet=controlnet,
        torch_dtype=torch.float32,
        local_files_only=True,
    ).to("mlu:0")
    pipe.vae.enable_slicing()
    pipe.vae.enable_tiling()
    return pipe


if __name__ == "__main__":
    config = (
        Path(__file__).resolve().parents[3]
        / "models/sdxl_zoe_depth_controlnet/config.json"
    )
    run_cli(load_pipeline, generate, config, __doc__)
