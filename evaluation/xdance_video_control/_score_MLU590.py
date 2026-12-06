"""Run the X-Dance DINO subject judge on MLU590."""

from pathlib import Path

import decord
import torch

from evaluation.xdance_video_control._score import score
from tianyi.platforms.MLU_590.precision import set_precision


def check_video(path):
    video = decord.VideoReader(path, num_threads=1)
    if len(video) != 33 or not abs(video.get_avg_fps() - 16) <= 1e-6:
        raise ValueError(f"Expected a 33-frame clip at 16 fps: {path}")


if __name__ == "__main__":
    torch.mlu.set_device(0)
    set_precision()
    score(Path("/outputs"), device="mlu:0", check_video=check_video)
