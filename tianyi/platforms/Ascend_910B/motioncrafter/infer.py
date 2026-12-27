"""Reconstruct point maps and scene flow with MotionCrafter on Ascend 910B."""

from functools import partial

import torch

from tianyi.models.motioncrafter import infer
from tianyi.platforms.Ascend_910B.device import use_fp32

# Keep antialiased resizing on the CPU until the pipeline casts the frames to FP16.
reconstruct = partial(infer.reconstruct, device="cpu")


def prepare_device():
    use_fp32()
    torch.set_num_threads(4)


def load_model():
    prepare_device()
    return infer.load_model("npu:0")


if __name__ == "__main__":
    prepare_device()
    infer.main("npu:0", frame_device="cpu")
