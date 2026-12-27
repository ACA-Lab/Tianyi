"""Restore a short video or a repeated image with ICEdit Insight."""

import imageio_ffmpeg
import torch

from tianyi.models.ltx23_iced_insight.infer import main
from tianyi.platforms.Ascend_910B.device import use_fp32

if __name__ == "__main__":
    use_fp32()
    with torch.inference_mode():
        main(ffmpeg=imageio_ffmpeg.get_ffmpeg_exe(), work_dir="/outputs")
