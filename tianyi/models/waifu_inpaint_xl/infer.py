"""Edit the full input canvas with Waifu-Inpaint-XL."""

from pathlib import Path

import torch
from diffusers import StableDiffusionXLInpaintPipeline

from tianyi.models.full_frame_inpainting import edit_full_frame
from tianyi.models.image_to_image import run_cli


def load_pipeline(config, *, device="cuda:0"):
    return StableDiffusionXLInpaintPipeline.from_pretrained(
        config["repo_id"],
        revision=config["revision"],
        torch_dtype=torch.float16,
        use_safetensors=True,
    ).to(device)


if __name__ == "__main__":
    run_cli(
        load_pipeline,
        edit_full_frame,
        Path(__file__).with_name("config.json"),
        __doc__,
    )
