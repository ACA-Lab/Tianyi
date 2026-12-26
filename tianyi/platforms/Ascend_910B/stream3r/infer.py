"""Estimate scene geometry with STream3R on Ascend 910B."""

import os
from functools import partial

os.environ["XFORMERS_DISABLED"] = "1"
os.environ["TORCH_COMPILE_DISABLE"] = "1"

import torch

from tianyi.models.stream3r import infer
from tianyi.platforms.Ascend_910B.device import use_fp32

depth_maps = infer.depth_maps
infer_scene = partial(infer.infer_scene, device="npu:0")


def load_model():
    use_fp32()
    torch.set_num_threads(4)
    return infer.load_model(device="npu:0")


if __name__ == "__main__":
    infer.main(load_model, infer_scene)
