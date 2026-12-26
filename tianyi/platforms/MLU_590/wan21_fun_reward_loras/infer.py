"""Run the Wan2.1-Fun HPS2.1 adapter on MLU590."""

import math
from pathlib import Path

import torch
from videox_fun.models import wan_transformer3d
from videox_fun.pipeline import pipeline_wan_fun_inpaint

from tianyi.models.wan21_fun import generate
from tianyi.platforms.MLU_590.a100_noise import normal_noise
from tianyi.platforms.MLU_590.precision import set_precision
from tianyi.platforms.MLU_590.wan21_fun_pose_kernels import keep_position_math_on_cpu

CONFIG = (
    Path(__file__).resolve().parents[3] / "models/wan21_fun_reward_loras/config.json"
)


def initial_noise(shape, *, generator, device, dtype):
    noise, _ = normal_noise(generator.initial_seed(), math.prod(shape))
    return torch.from_numpy(noise).reshape(shape).to(dtype).to(device)


if __name__ == "__main__":
    set_precision()
    keep_position_math_on_cpu(wan_transformer3d)
    pipeline_wan_fun_inpaint.randn_tensor = initial_noise
    generate(CONFIG, device="mlu:0")
