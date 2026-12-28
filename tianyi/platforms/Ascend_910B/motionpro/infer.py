"""Animate a still image with MotionPro on Ascend 910B."""

import os

import torch

from tianyi.platforms.Ascend_910B.cpu_noise import cpu_generator
from tianyi.platforms.Ascend_910B.device import use_fp32


def run(*, evaluate=False):
    use_fp32()
    torch.backends.mha.set_fastpath_enabled(False)
    torch.set_num_threads(6)
    os.environ["PATH"] = f"/opt/ffmpeg44/bin:{os.environ['PATH']}"
    os.environ["MPLBACKEND"] = "Agg"

    with cpu_generator():
        if evaluate:
            from evaluation.mcbench_mdvid.evaluate import main

            main(device="npu:0", tracker_device="cpu")
        else:
            from tianyi.models.motionpro.infer import main

            main(device="npu:0")


if __name__ == "__main__":
    run()
