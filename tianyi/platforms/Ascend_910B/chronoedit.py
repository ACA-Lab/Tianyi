"""Run the ChronoEdit denoiser on the NPU and draw the initial noise on CPU."""

from functools import partial
from unittest.mock import patch

import torch
from diffusers.pipelines.chronoedit import pipeline_chronoedit

from tianyi.models.chronoedit import edit_frame, load_pipeline
from tianyi.models.image_to_image import run_cli
from tianyi.platforms.Ascend_910B.device import use_fp32
from tianyi.platforms.Ascend_910B.noise import sfu_noise
from tianyi.platforms.Ascend_910B.unipc import solve_unipc


def run(config, input_size, description):
    use_fp32()
    with (
        patch.object(pipeline_chronoedit, "randn_tensor", sfu_noise),
        patch.object(torch.linalg, "solve", solve_unipc),
    ):
        run_cli(
            partial(load_pipeline, device="npu:0"),
            partial(edit_frame, input_size=input_size, device="cpu"),
            config,
            description,
        )
