"""Animate a reference image with HunyuanVideo 1.5 I2V Q4_K_S."""

from functools import partial
from pathlib import Path

from PIL import Image

from tianyi.models.comfy_video import run_image_to_video
from tianyi.models.ltxv_webp import encode_rgb_h264


def read_frames(files):
    for path in files:
        with Image.open(path) as frame:
            yield frame.convert("RGB")


def encode_video(files, output, *, ffmpeg):
    files = sorted(files)
    with Image.open(files[0]) as first:
        size = first.size
    encode_rgb_h264(
        read_frames(files),
        size,
        output,
        fps=24,
        faststart=True,
        ffmpeg=ffmpeg,
    )


def run(*, prepare_adapter=None, server_module=None, ffmpeg="/usr/bin/ffmpeg"):
    run_image_to_video(
        Path(__file__).resolve().parent,
        __doc__,
        prepare_adapter=prepare_adapter,
        server_module=server_module,
        copy_input=True,
        image_node="5",
        prompt_node="7",
        seed_nodes=("12",),
        save_node="17",
        encode=partial(encode_video, ffmpeg=ffmpeg),
    )


if __name__ == "__main__":
    run()
