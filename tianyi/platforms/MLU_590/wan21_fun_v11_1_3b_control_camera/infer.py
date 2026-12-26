"""Generate a leftward camera pan with Wan2.1-Fun on MLU590."""

from math import prod
from pathlib import Path

import torch
from videox_fun.models import wan_transformer3d
from videox_fun.pipeline import pipeline_wan_fun_control

from tianyi.models.wan21_fun import generate
from tianyi.platforms.MLU_590.a100_noise import normal_noise
from tianyi.platforms.MLU_590.precision import set_precision
from tianyi.platforms.MLU_590.wan21_fun_pose_kernels import keep_position_math_on_cpu
from tianyi.platforms.MLU_590.wan_rotary import cached_rotation

CONFIG = (
    Path(__file__).resolve().parents[3]
    / "models/wan21_fun_v11_1_3b_control_camera/config.json"
)


def camera_noise(shape, *, generator, device, dtype):
    noise, _ = normal_noise(generator.initial_seed(), prod(shape))
    # The reference BF16 latents store both signs of zero as +0.
    noise[noise == 0] = 0.0
    return torch.from_numpy(noise).reshape(shape).to(dtype).to(device)


if __name__ == "__main__":
    set_precision()
    torch.set_num_threads(8)
    keep_position_math_on_cpu(wan_transformer3d)
    wan_transformer3d.rope_apply = cached_rotation()
    pipeline_wan_fun_control.randn_tensor = camera_noise
    generate(CONFIG, device="mlu:0", placement="resident", keep_rotary_on_cpu=True)
