"""Generate a video from a text prompt with Wan2.1-Fun-1.3B-InP on MLU590."""

from pathlib import Path

import torch
from videox_fun.models import wan_transformer3d

from tianyi.models.wan21_fun import generate
from tianyi.platforms.MLU_590.precision import set_precision
from tianyi.platforms.MLU_590.wan21_fun_pose_kernels import keep_position_math_on_cpu
from tianyi.platforms.MLU_590.wan_rotary import cached_rotation

CONFIG = Path(__file__).resolve().parents[3] / "models/wan21_fun_1_3b_inp/config.json"

if __name__ == "__main__":
    set_precision()
    torch.set_num_threads(8)
    keep_position_math_on_cpu(wan_transformer3d)
    wan_transformer3d.rope_apply = cached_rotation()
    generate(CONFIG, device="mlu:0", placement="resident", keep_rotary_on_cpu=True)
