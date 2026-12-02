"""Generate a video with the two distilled Wan2.2 I2V experts."""

import subprocess
from pathlib import Path

import torch
from imageio_ffmpeg import get_ffmpeg_exe

from tianyi.models.wan_distilled_lightx2v import generate


def write_video(frames, path):
    _, height, width, _ = frames.shape
    command = [
        get_ffmpeg_exe(),
        "-y",
        "-f",
        "rawvideo",
        "-s",
        f"{width}x{height}",
        "-pix_fmt",
        "bgr24",
        "-r",
        "16",
        "-loglevel",
        "error",
        "-threads",
        "4",
        "-i",
        "-",
        "-vcodec",
        "libx264",
        "-pix_fmt",
        "yuv444p" if width % 2 or height % 2 else "yuv420p",
        "-an",
        str(path),
    ]
    with subprocess.Popen(command, stdin=subprocess.PIPE) as encoder:
        with encoder.stdin as stream:
            for frame in frames:
                pixels = (
                    frame.detach().mul(255).clamp_(0, 255).to(torch.uint8).cpu().numpy()
                )
                stream.write(pixels[..., ::-1].tobytes())
        if encoder.wait():
            raise subprocess.CalledProcessError(encoder.returncode, command)


if __name__ == "__main__":
    generate(Path(__file__).with_name("config.json"), save_video=write_video)
