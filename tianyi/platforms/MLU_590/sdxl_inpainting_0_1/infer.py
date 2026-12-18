"""Inpaint the full image with SDXL 1.0 on MLU590."""

from pathlib import Path
from unittest.mock import patch

import torch

from tianyi.models.image_to_image import run_cli
from tianyi.platforms.MLU_590.sd15_diffusers import prepare_runtime
from tianyi.platforms.MLU_590.sdxl_philox import draw_noise

CONFIG = Path(__file__).resolve().parents[3] / "models/sdxl_inpainting_0_1/config.json"


def load_pipeline(config):
    prepare_runtime()
    from diffusers import AutoPipelineForInpainting

    torch.set_num_threads(8)
    return AutoPipelineForInpainting.from_pretrained(
        config["repo_id"],
        revision=config["revision"],
        variant="fp16",
        torch_dtype=torch.float16,
        use_safetensors=True,
        add_watermarker=False,
    ).to("mlu:0")


def edit(pipe, request, sampling):
    from diffusers.models.autoencoders import vae
    from diffusers.pipelines.stable_diffusion_xl import (
        pipeline_stable_diffusion_xl_inpaint,
    )

    from tianyi.models.full_frame_inpainting import edit_full_frame

    # Both VAE draws share the A100 generator stream with the initial noise.
    with (
        patch.object(vae, "randn_tensor", draw_noise),
        patch.object(pipeline_stable_diffusion_xl_inpaint, "randn_tensor", draw_noise),
    ):
        edit_full_frame(
            pipe,
            request,
            sampling,
            size=1024,
            generator_device="mlu:0",
            mask_mode="RGB",
        )


if __name__ == "__main__":
    run_cli(load_pipeline, edit, CONFIG, __doc__)
