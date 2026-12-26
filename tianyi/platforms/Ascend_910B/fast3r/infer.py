"""Run Fast3R ViT-Large 512 on Ascend 910B."""

import os
from functools import partial

os.environ["XFORMERS_DISABLED"] = "1"
os.environ["TORCH_COMPILE_DISABLE"] = "1"

from tianyi.models.fast3r import infer
from tianyi.platforms.Ascend_910B.device import use_fp32

predict_poses = partial(infer.predict_poses, device="npu")


def load_model():
    use_fp32()
    return infer.load_model(device="npu")


if __name__ == "__main__":
    infer.main(load_model, predict_poses)
