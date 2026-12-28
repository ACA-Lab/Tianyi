"""Predict both point maps in the first camera's coordinate system."""

from contextlib import nullcontext

from slam3r import models

from tianyi.models.slam3r_i2p import infer
from tianyi.platforms.Ascend_910B.device import use_fp32


def infer_scene(paths):
    use_fp32()
    # SLAM3R synchronizes CUDA at both ends of each NVTX range.
    models.MyNvtxRange = nullcontext
    return infer.infer_scene(paths, device="npu:0")


if __name__ == "__main__":
    infer.run(infer_scene, __doc__)
