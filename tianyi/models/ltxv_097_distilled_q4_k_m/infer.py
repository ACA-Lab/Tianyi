"""Animate a reference image with the Q4_K_M LTXV 0.9.7 distilled checkpoint."""

import subprocess
from pathlib import Path

from PIL import Image

from tianyi.models.comfy_video import run_image_to_video


def encode_frames(frames, output, *, ffmpeg="ffmpeg"):
    command = [
        ffmpeg,
        "-hide_banner",
        "-loglevel",
        "error",
        "-y",
        "-f",
        "rawvideo",
        "-pix_fmt",
        "rgb24",
        "-s",
        "768x512",
        "-r",
        "24",
        "-i",
        "-",
        "-an",
        "-c:v",
        "libx264",
        "-crf",
        "18",
        "-pix_fmt",
        "yuv420p",
        "-movflags",
        "+faststart",
        str(output),
    ]
    with subprocess.Popen(command, stdin=subprocess.PIPE) as encoder:
        with encoder.stdin as stream:
            for frame in frames:
                with Image.open(frame) as image:
                    stream.write(image.convert("RGB").tobytes())
        if encoder.wait():
            raise subprocess.CalledProcessError(encoder.returncode, command)


if __name__ == "__main__":
    run_image_to_video(
        Path(__file__).resolve().parent,
        __doc__,
        image_node="7",
        prompt_node="4",
        seed_nodes=("11",),
        save_node="13",
        encode=encode_frames,
    )
