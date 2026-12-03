"""Generate a clip with the Wan Cyberpunk Realistic adapter."""

import subprocess
from pathlib import Path

from PIL import Image, ImageSequence

from tianyi.models.comfy_video import run_image_workflow


def encode_ffv1(files, output):
    with Image.open(files[0]) as clip:
        frames = b"".join(
            frame.convert("RGB").tobytes() for frame in ImageSequence.Iterator(clip)
        )
        command = [
            "ffmpeg",
            "-v",
            "error",
            "-y",
            "-f",
            "rawvideo",
            "-pix_fmt",
            "rgb24",
            "-s",
            f"{clip.width}x{clip.height}",
            "-r",
            "8",
            "-i",
            "-",
            "-an",
            "-c:v",
            "ffv1",
            "-level",
            "3",
            "-g",
            "1",
            "-pix_fmt",
            "bgr0",
            "-f",
            "matroska",
            str(output),
        ]
        subprocess.run(command, input=frames, check=True)


if __name__ == "__main__":
    run_image_workflow(
        Path(__file__).resolve().parent,
        __doc__,
        image_node="4",
        prompt_node="5",
        copy_input=True,
        seed_nodes=("10",),
        seed_field="seed",
        save_node="12",
        encode=encode_ffv1,
    )
