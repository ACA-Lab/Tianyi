import os
from pathlib import Path
from unittest.mock import patch

import torch

from tianyi.platforms.Ascend_910B.device import use_fp32
from tianyi.platforms.Ascend_910B.noise import draw_noise


@torch.inference_mode()
def main():
    os.environ.update(
        VIDEOX_ATTENTION_TYPE="SDPA", XFORMERS_DISABLED="1", TORCH_COMPILE_DISABLE="1"
    )
    use_fp32()
    torch.set_num_threads(4)
    from videox_fun.pipeline import pipeline_wan2_2_fun_control

    from tianyi.models.wan22_fun import generate

    config = (
        Path(__file__).resolve().parents[3] / "models/wan22_fun_5b_control/config.json"
    )
    with patch.object(pipeline_wan2_2_fun_control, "randn_tensor", draw_noise):
        generate(config, device="npu:0", rope_device="cpu", generator_device="cpu")


if __name__ == "__main__":
    main()
