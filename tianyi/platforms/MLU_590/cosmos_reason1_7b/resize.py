"""Keep the CPU bicubic interpolation used by Cosmos Reason1 on A100."""

import os
import subprocess
import sys
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import torch


def resize_video(video, size, *, interpolation, antialias):
    if video.dtype != torch.uint8 or interpolation.value != "bicubic" or not antialias:
        raise ValueError("Expected uint8 video and antialiased bicubic resizing")
    with TemporaryDirectory(dir="/dev/shm") as work:
        source = Path(work) / "video.npy"
        # Decord supplies channels-last frames. Preserve those strides during resize.
        np.save(source, video.permute(0, 2, 3, 1).numpy(), allow_pickle=False)
        subprocess.run(
            [sys.executable, "-S", __file__, source, *map(str, size)],
            env={**os.environ, "PYTHONPATH": "/opt/tianyi/cosmos-h-resize"},
            check=True,
        )
        return torch.from_numpy(np.load(source, allow_pickle=False)).permute(0, 3, 1, 2)


if __name__ == "__main__":
    source, height, width = sys.argv[1:]
    video = torch.from_numpy(np.load(source, allow_pickle=False)).permute(0, 3, 1, 2)
    frames = torch.nn.functional.interpolate(
        video.float(),
        size=(int(height), int(width)),
        mode="bicubic",
        align_corners=False,
        antialias=True,
    )
    pixels = frames.clamp(0, 255).round().byte().permute(0, 2, 3, 1)
    np.save(source, pixels.numpy(), allow_pickle=False)
