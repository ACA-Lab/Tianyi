"""Generate videos with CogVideoX-Fun V1.1 reward LoRAs on MLU590."""

import sys
from unittest.mock import patch

import torch

from tianyi.platforms.MLU_590.a100_noise import initial_noise
from tianyi.platforms.MLU_590.sd15_diffusers import prepare_runtime


def main():
    prepare_runtime()
    torch.set_num_threads(8)
    sys.modules["apex.normalization"] = None

    from videox_fun.pipeline import pipeline_cogvideox_fun_inpaint

    from tianyi.models.cogvideox_fun_v11_reward_loras import infer

    with patch.object(pipeline_cogvideox_fun_inpaint, "randn_tensor", initial_noise):
        infer.main(device="mlu:0")


if __name__ == "__main__":
    main()
