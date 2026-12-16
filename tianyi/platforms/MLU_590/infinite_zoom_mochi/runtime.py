"""Match Genmo's CUDA noise and MoviePy frame timing on MLU590."""

import math
import subprocess

import imageio_ffmpeg
import numpy as np
import torch

from tianyi.platforms.MLU_590.a100_noise import normal_noise


def initial_noise(shape, *, seed, device, dtype):
    torch.randn(shape, device=device, dtype=dtype)
    noise, _ = normal_noise(seed, math.prod(shape))
    return torch.from_numpy(noise).reshape(shape).to(device=device, dtype=dtype)


def save_video(frames, output_path, fps=30):
    height, width = frames.shape[1:3]
    pixels = np.clip(frames * 255, 0, 255).astype(np.uint8)
    # MoviePy samples the final frame twice for a 37-frame clip at 30 fps.
    encoded = np.concatenate((pixels, pixels[-1:]))
    subprocess.run(
        [
            imageio_ffmpeg.get_ffmpeg_exe(),
            "-hide_banner",
            "-loglevel",
            "error",
            "-y",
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
            "-preset",
            "medium",
            "-pix_fmt",
            "yuv420p",
            "-r",
            str(fps),
            output_path,
        ],
        input=encoded.tobytes(),
        check=True,
    )
