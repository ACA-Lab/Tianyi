"""Generate Wan2.1 Fun Control clips on MetaX C500."""

from pathlib import Path
from unittest.mock import patch

import torch
from diffusers.utils.torch_utils import randn_tensor
from videox_fun.pipeline import pipeline_wan_fun_control

from tianyi.models.wan21_fun_1_3b_control import infer
from tianyi.platforms.MUXI_C500.pyramid_flow_sd3.noise import normal


def draw_noise(shape, *, generator, device, dtype):
    noise = randn_tensor(shape, generator=generator, device=device, dtype=dtype)
    values = normal(generator.initial_seed(), noise.numel()) + 0.0
    return noise.copy_(torch.from_numpy(values).view_as(noise))


if __name__ == "__main__":
    with patch.object(pipeline_wan_fun_control, "randn_tensor", draw_noise):
        infer.generate(Path(__file__).with_name("config.json"))
