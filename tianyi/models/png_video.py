"""Encode a ComfyUI sequence of PNG frames using FFmpeg."""

import subprocess
from pathlib import Path
from tempfile import TemporaryDirectory

import imageio_ffmpeg


def encode_frames(files, output, *, fps=8, crf=None, ffmpeg=None, preset=None):
    with TemporaryDirectory() as folder:
        frames = Path(folder)
        for index, source in enumerate(files):
            (frames / f"{index:04d}.png").symlink_to(source)
        subprocess.run(
            [
                ffmpeg or imageio_ffmpeg.get_ffmpeg_exe(),
                "-y",
                "-framerate",
                str(fps),
                "-i",
                frames / "%04d.png",
                "-c:v",
                "libx264",
                "-pix_fmt",
                "yuv420p",
                *(("-crf", str(crf)) if crf is not None else ()),
                *(("-preset", preset) if preset is not None else ()),
                output,
            ],
            check=True,
        )
