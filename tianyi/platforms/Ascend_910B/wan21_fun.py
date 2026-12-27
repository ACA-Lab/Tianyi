"""Run Wan2.1-Fun on one Ascend 910B."""

import os
from pathlib import Path
from unittest.mock import patch

import torch

from tianyi.platforms.Ascend_910B.device import use_fp32
from tianyi.platforms.Ascend_910B.noise import draw_noise


def main(name, *, prepare=None):
    os.environ.update(
        VIDEOX_ATTENTION_TYPE="SDPA", XFORMERS_DISABLED="1", TORCH_COMPILE_DISABLE="1"
    )
    use_fp32()
    torch.set_num_threads(4)
    from videox_fun.pipeline import pipeline_wan_fun_control, pipeline_wan_fun_inpaint

    from tianyi.models.wan21_fun import generate, load_pipeline

    def load(config):
        pipe = load_pipeline({**config, "placement": "npu"}, device="npu:0")
        if prepare:
            prepare(pipe)
        return pipe

    config = Path(__file__).resolve().parents[2] / "models" / name / "config.json"
    with (
        patch.object(pipeline_wan_fun_control, "randn_tensor", draw_noise),
        patch.object(pipeline_wan_fun_inpaint, "randn_tensor", draw_noise),
    ):
        generate(config, loader=load, generator_device="cpu")
