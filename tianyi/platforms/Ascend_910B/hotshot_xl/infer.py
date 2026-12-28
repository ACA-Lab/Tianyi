"""Generate an eight-frame clip with Hotshot-XL on Ascend 910B."""

from pathlib import Path

import torch

from tianyi.models.hotshot_video import generate
from tianyi.models.hotshot_xl import infer
from tianyi.platforms.Ascend_910B.cpu_noise import cpu_generator
from tianyi.platforms.Ascend_910B.device import use_fp32

if __name__ == "__main__":
    use_fp32()
    with cpu_generator(), torch.inference_mode():
        generate(Path(infer.__file__).with_name("config.json"), device="npu:0")
