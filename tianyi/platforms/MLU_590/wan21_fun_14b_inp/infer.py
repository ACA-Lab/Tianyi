"""Animate a still image with Wan2.1-Fun-14B-InP on MLU590."""

from pathlib import Path

import torch

from tianyi.platforms.MLU_590.sd15_diffusers import prepare_runtime
from tianyi.platforms.MLU_590.wan21_fun_pose_kernels import keep_position_math_on_cpu
from tianyi.platforms.MLU_590.wan_fun_rotary import grid_rotation

CONFIG = Path(__file__).resolve().parents[3] / "models/wan21_fun_14b_inp/config.json"


def main():
    prepare_runtime()
    from flash_attn import flash_attn_varlen_func
    from videox_fun.models import attention_utils, wan_transformer3d

    from tianyi.models.wan21_fun import generate

    torch.set_num_threads(8)
    attention_utils.flash_varlen = flash_attn_varlen_func
    keep_position_math_on_cpu(wan_transformer3d)
    wan_transformer3d.rope_apply = grid_rotation()
    generate(CONFIG, device="mlu:0", keep_rotary_on_cpu=True)


if __name__ == "__main__":
    main()
