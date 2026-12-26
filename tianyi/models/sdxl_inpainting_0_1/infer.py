"""Inpaint the full input canvas with the Diffusers SDXL 1.0 inpainting model."""

from functools import partial
from pathlib import Path

import torch
from diffusers import AutoPipelineForInpainting

from tianyi.models.full_frame_inpainting import edit_full_frame
from tianyi.models.image_to_image import run_cli


def load_pipeline(config, *, device="cuda:0"):
    return AutoPipelineForInpainting.from_pretrained(
        config["repo_id"],
        revision=config["revision"],
        variant="fp16",
        torch_dtype=torch.float16,
        use_safetensors=True,
        add_watermarker=False,
    ).to(device)


if __name__ == "__main__":
    run_cli(
        load_pipeline,
        partial(edit_full_frame, size=1024),
        Path(__file__).with_name("config.json"),
        __doc__,
    )
