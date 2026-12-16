"""Run Warvito's SDXL motion adapter on MLU590."""

from pathlib import Path
from unittest.mock import patch

import torch

from tianyi.platforms.MLU_590.a100_noise import draw_fp16_latents
from tianyi.platforms.MLU_590.sd15_diffusers import prepare_runtime


def main():
    prepare_runtime()
    from diffusers.pipelines.animatediff import pipeline_animatediff_sdxl

    from tianyi.models.animatediff_motion_sdxl_beta.infer import (
        load_pipeline,
        write_rgb,
    )
    from tianyi.models.video_diffusion import run_cli

    config = (
        Path(__file__).resolve().parents[3]
        / "models/animatediff_motion_sdxl_beta/config.json"
    )
    torch.set_num_threads(4)
    with patch.object(pipeline_animatediff_sdxl, "randn_tensor", draw_fp16_latents):
        run_cli(
            load_pipeline,
            config,
            save_video=write_rgb,
            placement_override="resident",
            resident_device="mlu:0",
            generator_device="mlu:0",
        )


if __name__ == "__main__":
    main()
