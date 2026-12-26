"""Resize raw Open-H RGB with the CPU TorchVision build used for validation."""

import os
import subprocess
import sys
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np


def resize_frames(frames):
    # The Torch build in the MLU runtime rounds some pixels differently.
    with TemporaryDirectory() as work:
        source = Path(work) / "raw.npy"
        target = Path(work) / "resized.npy"
        np.save(source, frames, allow_pickle=False)
        subprocess.run(
            [sys.executable, "-S", __file__, source, target],
            env={**os.environ, "PYTHONPATH": "/opt/tianyi/cosmos-h-resize"},
            check=True,
        )
        return np.load(target, allow_pickle=False)


def main():
    import torch
    from torchvision.transforms import InterpolationMode, Resize

    torch.set_num_threads(1)
    source, target = sys.argv[1:]
    frames = torch.from_numpy(np.load(source, allow_pickle=False)).to(torch.float32)
    frames = (frames / 255).permute(0, 3, 1, 2)
    frames = Resize(
        (288, 512), interpolation=InterpolationMode.BILINEAR, antialias=True
    )(frames)
    pixels = torch.clamp(frames * 255, 0, 255).to(torch.uint8).permute(0, 2, 3, 1)
    np.save(target, pixels.contiguous().numpy())


if __name__ == "__main__":
    main()
