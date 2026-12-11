"""Generate a Wan-Alpha transparent animation and its checkerboard preview."""

import shutil
from pathlib import Path

from PIL import Image, ImageSequence

from tianyi.models.comfy_video import run_text_workflow
from tianyi.models.video_diffusion import write_video


def export_video(files, output):
    preview, frames = files
    with Image.open(preview) as image:
        write_video(ImageSequence.Iterator(image), output, fps=16)
    shutil.copyfile(frames, output.with_suffix(".zip"))


def main(*, extra_server_args=()):
    run_text_workflow(
        Path(__file__).resolve().parent,
        "6",
        __doc__,
        seed_nodes=("3",),
        seed_field="seed",
        save_node="73",
        encode=export_video,
        extra_server_args=extra_server_args,
    )


if __name__ == "__main__":
    main()
