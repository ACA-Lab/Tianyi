"""Run Human3R on Ascend 910B."""

import os

os.environ["XFORMERS_DISABLED"] = "1"
os.environ["TORCH_COMPILE_DISABLE"] = "1"

from tianyi.models.human3r import infer
from tianyi.platforms.Ascend_910B.device import use_fp32


def predict(frames):
    use_fp32()
    return infer.predict(frames, device="npu")


if __name__ == "__main__":
    infer.main(predict)
