"""Generate a video with Spectro-2B."""

import subprocess
from pathlib import Path
from tempfile import TemporaryDirectory

import imageio_ffmpeg

from tianyi.models.comfy_video import run_text_workflow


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


if __name__ == "__main__":
    run_text_workflow(
        Path(__file__).resolve().parent,
        "4",
        __doc__,
        seed_nodes=("7",),
        save_node="9",
        encode=encode_frames,
    )
