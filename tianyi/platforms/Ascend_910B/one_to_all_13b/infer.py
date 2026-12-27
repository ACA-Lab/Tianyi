"""Animate a reference with One-to-All 1.3B on Ascend 910B."""

from unittest.mock import patch

import torch
from opensora.sample import pipeline_wanx_vhuman_tokenreplace as pipeline

from tianyi.models.one_to_all_13b.infer import main
from tianyi.platforms.Ascend_910B.device import use_fp32
from tianyi.platforms.Ascend_910B.noise import draw_noise

if __name__ == "__main__":
    use_fp32()
    torch.set_num_threads(4)
    with patch.object(pipeline, "randn_tensor", draw_noise):
        main()
