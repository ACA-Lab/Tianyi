"""Score the 32 saved frames of each HyperMotion clip with DINO."""

from pathlib import Path

import decord
import torch
from vbench2_beta_i2v import i2v_subject

from evaluation.xdance_video_control._score import score
from tianyi.platforms.MLU_590.precision import set_precision


def check_video(path):
    video = decord.VideoReader(path, num_threads=1)
    if len(video) != 32 or abs(video.get_avg_fps() - 16) > 1e-6:
        raise ValueError(f"Expected 32 frames at 16 fps in {path}")


if __name__ == "__main__":
    torch.mlu.set_device(0)
    set_precision()
    # TorchVision 0.15 on A100 antialiases the PIL reference only.
    frame_transform = i2v_subject.dino_transform_internet()
    frame_transform.transforms[0].antialias = False
    i2v_subject.dino_transform_internet = lambda: frame_transform
    score(Path("/outputs"), device="mlu:0", check_video=check_video)
