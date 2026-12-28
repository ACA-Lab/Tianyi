"""Run the two Hi3D orbit stages on Ascend 910B."""

import os
from functools import partial
from pathlib import Path

import torch

from tianyi.models.hi3d import infer
from tianyi.platforms.Ascend_910B.cpu_noise import cpu_generator
from tianyi.platforms.Ascend_910B.device import use_fp32
from tianyi.platforms.Ascend_910B.vtdm import VideoNoise


def stage_noise(model, seed):
    # Both stages share a stream between the video latent and image conditioning.
    draw = VideoNoise(seed)
    model.condition_noise = draw.like
    return partial(draw, dtype=torch.float32)


def run(main):
    use_fp32()
    torch.backends.mha.set_fastpath_enabled(False)
    os.environ.setdefault("U2NET_HOME", str(Path(torch.hub.get_dir()).parent / "u2net"))
    with cpu_generator():
        main(device="npu:0", noise_factory=stage_noise)


if __name__ == "__main__":
    run(infer.main)
