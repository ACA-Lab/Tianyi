"""Fill a full-frame mask with DreamShaper 8 inpainting."""

from functools import partial
from pathlib import Path

import torch
from diffusers import StableDiffusionInpaintPipeline

from tianyi.models.full_frame_inpainting import edit_full_frame
from tianyi.models.image_to_image import run_cli


def load_pipeline(config, *, device="cuda:0"):
    return StableDiffusionInpaintPipeline.from_pretrained(
        config["repo_id"],
        revision=config["revision"],
        torch_dtype=torch.float16,
        safety_checker=None,
        requires_safety_checker=False,
    ).to(device)


if __name__ == "__main__":
    run_cli(
        load_pipeline,
        partial(edit_full_frame, size=512),
        Path(__file__).with_name("config.json"),
        __doc__,
    )
