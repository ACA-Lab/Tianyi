"""Resize the pose frames with the TorchVision 0.21 CPU kernels."""

import os
import subprocess
import sys
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np


def get_skeleton(skeleton_path, video_length, frame_skeleton_stride):
    import decord
    import torch

    video = decord.VideoReader(str(skeleton_path))
    indices = list(
        range(0, video_length * frame_skeleton_stride, frame_skeleton_stride)
    )
    with TemporaryDirectory() as work:
        frames = Path(work) / "frames.npy"
        np.save(frames, video.get_batch(indices).asnumpy(), allow_pickle=False)
        subprocess.run(
            [sys.executable, "-S", __file__, frames],
            env={**os.environ, "PYTHONPATH": "/opt/tianyi/cosmos-h-resize"},
            check=True,
        )
        pose = torch.from_numpy(np.load(frames, allow_pickle=False))
    return pose, pose.permute(0, 1, 3, 4, 2).contiguous()


if __name__ == "__main__":
    import torch
    from torchvision.transforms import Resize
    from torchvision.transforms._transforms_video import CenterCropVideo

    torch.set_num_threads(4)
    path = sys.argv[1]
    frames = torch.from_numpy(np.load(path, allow_pickle=False)).float()
    resized = Resize(512, antialias=True)(frames.permute(3, 0, 1, 2))
    pose = CenterCropVideo(512)(resized).permute(1, 0, 2, 3) / 255
    np.save(path, pose.unsqueeze(0).numpy(), allow_pickle=False)
