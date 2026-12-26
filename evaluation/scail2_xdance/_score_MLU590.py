"""Score SCAIL-2 clips with the archived VBench-I2V DINO subject metric."""

from pathlib import Path

import decord
import torch
import torch_mlu  # noqa: F401

from evaluation.xdance_video_control._score import score


def check_video(path):
    video = decord.VideoReader(path, num_threads=1)
    if (
        len(video) != 33
        or not abs(video.get_avg_fps() - 16) <= 1e-6
        or video[0].shape[:2] != (896, 512)
    ):
        raise ValueError(f"Expected 33 frames at 512×896 and 16 fps: {path}")


if __name__ == "__main__":
    torch.mlu.set_device(0)
    score(Path("/outputs"), device="mlu:0", check_video=check_video)
