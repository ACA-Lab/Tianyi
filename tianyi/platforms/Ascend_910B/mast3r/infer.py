"""Run MASt3R on Ascend 910B."""

import os

os.environ["XFORMERS_DISABLED"] = "1"
os.environ["TORCH_COMPILE_DISABLE"] = "1"

from tianyi.models.mast3r import infer
from tianyi.platforms.Ascend_910B.device import use_fp32

if __name__ == "__main__":
    use_fp32()
    infer.main(device="npu")
