"""Generate videos with HYVReward on MetaX C500."""

import subprocess

import imageio_ffmpeg
import torch

from tianyi.models.hyv_reward.infer import main


def encode_video(video, output, *, fps):
    frames = video[0].permute(1, 2, 3, 0)
    height, width = frames.shape[1:3]
    rgb = (frames.clamp(0, 1) * 255).to(device="cpu", dtype=torch.uint8)
    subprocess.run(
        [
            imageio_ffmpeg.get_ffmpeg_exe(),
            "-y",
            "-loglevel",
            "error",
            "-f",
            "rawvideo",
            "-pix_fmt",
            "rgb24",
            "-s",
            f"{width}x{height}",
            "-r",
            str(fps),
            "-i",
            "-",
            "-an",
            "-c:v",
            "libx264",
            "-pix_fmt",
            "yuv420p",
            "-crf",
            "23",
            output,
        ],
        input=rgb.contiguous().numpy().tobytes(),
        check=True,
    )


if __name__ == "__main__":
    main(encode=encode_video)
