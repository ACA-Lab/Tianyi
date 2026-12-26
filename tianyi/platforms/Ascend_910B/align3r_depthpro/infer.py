"""Run Align3R Depth Pro on Ascend 910B."""

import os

os.environ["XFORMERS_DISABLED"] = "1"
os.environ["TORCH_COMPILE_DISABLE"] = "1"

from tianyi.models.align3r_depthpro import infer
from tianyi.platforms.Ascend_910B.device import use_fp32


def infer_scene(paths):
    use_fp32()
    return infer.infer_scene(paths, device="npu")


if __name__ == "__main__":
    infer.main(infer_scene)
