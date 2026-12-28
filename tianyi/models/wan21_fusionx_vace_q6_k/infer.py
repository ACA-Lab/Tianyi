"""Animate a reference image with Wan2.1 T2V FusionX VACE Q6_K."""

import subprocess
from pathlib import Path
from tempfile import TemporaryDirectory

from PIL import Image, ImageSequence

from tianyi.models.comfy_video import run_image_to_video


def encode_frames(files, output, *, ffmpeg="ffmpeg"):
    with TemporaryDirectory() as directory:
        folder = Path(directory)
        with Image.open(files[0]) as animation:
            for index, frame in enumerate(ImageSequence.Iterator(animation)):
                frame.convert("RGB").save(folder / f"{index:04d}.png")
        subprocess.run(
            [
                ffmpeg,
                "-v",
                "error",
                "-y",
                "-framerate",
                "16",
                "-i",
                folder / "%04d.png",
                "-frames:v",
                "49",
                "-c:v",
                "libx264",
                "-crf",
                "18",
                "-pix_fmt",
                "yuv420p",
                "-movflags",
                "+faststart",
                output,
            ],
            check=True,
        )


if __name__ == "__main__":
    run_image_to_video(
        Path(__file__).resolve().parent,
        __doc__,
        copy_input=True,
        image_node="4",
        prompt_node="5",
        seed_nodes=("9",),
        seed_field="seed",
        save_node="12",
        encode=encode_frames,
    )
