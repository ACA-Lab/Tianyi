"""Animate a prompt with TemporalDiff and Stable Diffusion 1.5 on MLU590."""

from pathlib import Path
from unittest.mock import patch

import torch

from tianyi.models.video_diffusion import run_cli
from tianyi.platforms.MLU_590.a100_noise import draw_fp16_latents
from tianyi.platforms.MLU_590.sd15_diffusers import prepare_runtime

if __name__ == "__main__":
    prepare_runtime()
    torch.set_num_threads(4)

    from diffusers.pipelines.animatediff import pipeline_animatediff
    from diffusers.utils import export_to_video

    from tianyi.models.animatediff_motion import load_single_file

    with patch.object(pipeline_animatediff, "randn_tensor", draw_fp16_latents):
        run_cli(
            load_single_file,
            Path(__file__).resolve().parents[3] / "models/temporal_diff/config.json",
            save_video=export_to_video,
            resident_device="mlu:0",
            generator_device="mlu:0",
        )
