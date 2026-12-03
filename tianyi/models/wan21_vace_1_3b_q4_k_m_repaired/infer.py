"""Generate subject-conditioned clips with the repaired Wan2.1 VACE 1.3B Q4_K_M."""

import subprocess
from pathlib import Path

from PIL import Image, ImageSequence

from tianyi.models.comfy_video import run_image_to_video

from .checkpoint import prepare_checkpoint


def encode_frames(files, output):
    with Image.open(files[0]) as animation:
        command = [
            "ffmpeg",
            "-y",
            "-v",
            "error",
            "-f",
            "rawvideo",
            "-pixel_format",
            "rgb24",
            "-video_size",
            f"{animation.width}x{animation.height}",
            "-framerate",
            "16",
            "-i",
            "pipe:0",
            "-an",
            "-c:v",
            "libx264",
            "-crf",
            "18",
            "-pix_fmt",
            "yuv420p",
            str(output),
        ]
        with subprocess.Popen(command, stdin=subprocess.PIPE) as encoder:
            with encoder.stdin as stream:
                for frame in ImageSequence.Iterator(animation):
                    stream.write(frame.convert("RGB").tobytes())
            if encoder.wait():
                raise subprocess.CalledProcessError(encoder.returncode, command)


if __name__ == "__main__":
    run_image_to_video(
        Path(__file__).resolve().parent,
        __doc__,
        copy_input=True,
        image_node="6",
        prompt_node="4",
        seed_nodes=("9",),
        seed_field="seed",
        save_node="11",
        encode=encode_frames,
        prepare_adapter=prepare_checkpoint,
    )
