"""Generate a five-frame ChronoEdit transition from an image and prompt."""

import subprocess
from functools import partial
from pathlib import Path
from tempfile import TemporaryDirectory

from tianyi.models.comfy_video import run_image_workflow


def encode_clip(frames, output, *, ffmpeg="ffmpeg"):
    if len(frames) != 5:
        raise ValueError(f"Expected five decoded frames, got {len(frames)}")
    with TemporaryDirectory(prefix="chronoedit-frames-") as directory:
        target = Path(directory)
        for index, frame in enumerate(frames):
            (target / f"frame_{index:03d}.png").symlink_to(frame)
        subprocess.run(
            [
                ffmpeg,
                "-y",
                "-v",
                "error",
                "-framerate",
                "5",
                "-i",
                str(target / "frame_%03d.png"),
                "-frames:v",
                "5",
                "-an",
                "-c:v",
                "libx264",
                "-preset",
                "medium",
                "-crf",
                "18",
                "-pix_fmt",
                "yuv420p",
                "-movflags",
                "+faststart",
                str(output),
            ],
            check=True,
        )


def main(*, ffmpeg="ffmpeg", server_args=None):
    run_image_workflow(
        Path(__file__).resolve().parent,
        __doc__,
        image_node="7",
        prompt_node="9",
        seed_nodes=("12",),
        seed_field="seed",
        save_node="14",
        copy_input=True,
        encode=partial(encode_clip, ffmpeg=ffmpeg),
        server_args=server_args,
    )


if __name__ == "__main__":
    main()
