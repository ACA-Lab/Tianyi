"""Run Wan2.1-Fun on one Ascend 910B."""

import math
import os
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch

from tianyi.platforms.Ascend_910B.device import use_fp32
from tianyi.platforms.Ascend_910B.noise import normal_block


def draw_noise(shape, *, generator, device, dtype):
    # Each request draws one video latent, up to four values per A100 thread.
    size = math.prod(shape)
    block = 4 * 108 * 2048
    values = np.empty(size, dtype=np.float32)
    for counter, start in enumerate(range(0, size, block)):
        part = values[start : start + block]
        part[:] = normal_block(generator.initial_seed(), part.shape, counter)
    return torch.from_numpy(values.reshape(shape)).to(dtype).to(device)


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
