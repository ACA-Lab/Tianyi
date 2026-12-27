"""Edit a masked region with MagicQuill on Ascend 910B."""

import torch

from tianyi.models.magicquill.infer import main
from tianyi.platforms.Ascend_910B.attention import fp32_attention
from tianyi.platforms.Ascend_910B.cpu_noise import cpu_generator
from tianyi.platforms.Ascend_910B.device import use_fp32

if __name__ == "__main__":
    use_fp32()
    with torch.inference_mode(), cpu_generator(), fp32_attention():
        main()
