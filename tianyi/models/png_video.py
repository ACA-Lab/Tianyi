"""Encode a ComfyUI sequence of PNG frames at 8 fps using FFmpeg."""

import subprocess
from pathlib import Path
from tempfile import TemporaryDirectory

import imageio_ffmpeg


def encode_frames(files, output):
    with TemporaryDirectory() as folder:
        frames = Path(folder)
        for index, source in enumerate(files):
            (frames / f"{index:04d}.png").symlink_to(source)
        subprocess.run(
            [
                imageio_ffmpeg.get_ffmpeg_exe(),
                "-y",
                "-framerate",
                "8",
                "-i",
                frames / "%04d.png",
                "-c:v",
                "libx264",
                "-pix_fmt",
                "yuv420p",
                output,
            ],
            check=True,
        )
