"""Edit a full-frame mask with the RealVisXL V4.0 inpainting model."""

from functools import partial
from pathlib import Path

import torch
from diffusers import StableDiffusionXLInpaintPipeline

from tianyi.models.full_frame_inpainting import edit_full_frame
from tianyi.models.image_to_image import run_cli


def load_pipeline(config, *, device="cuda:0"):
    return StableDiffusionXLInpaintPipeline.from_pretrained(
        config["repo_id"],
        revision=config["revision"],
        variant="fp16",
        torch_dtype=torch.float16,
    ).to(device)


if __name__ == "__main__":
    run_cli(
        load_pipeline,
        partial(edit_full_frame, size=768),
        Path(__file__).with_name("config.json"),
        __doc__,
    )
