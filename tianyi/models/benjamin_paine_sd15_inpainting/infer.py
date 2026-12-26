"""Edit a full-frame mask with Benjamin Paine's SD 1.5 inpainting release."""

from functools import partial
from pathlib import Path

import torch
from diffusers import StableDiffusionInpaintPipeline

from tianyi.models.full_frame_inpainting import edit_full_frame
from tianyi.models.image_to_image import run_cli
from tianyi.models.modelscope_files import download_files


def load_pipeline(config, *, device="cuda:0"):
    weights = download_files(**config["checkpoint"])
    return StableDiffusionInpaintPipeline.from_pretrained(
        weights,
        torch_dtype=torch.float16,
        use_safetensors=True,
        safety_checker=None,
        local_files_only=True,
    ).to(device)


if __name__ == "__main__":
    run_cli(
        load_pipeline,
        partial(edit_full_frame, size=512),
        Path(__file__).with_name("config.json"),
        __doc__,
    )
