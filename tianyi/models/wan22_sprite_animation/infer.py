"""Animate a reference image with the Wan2.2 Attack Sprite adapters."""

from functools import partial
from pathlib import Path

from tianyi.models.comfy_video import run_image_workflow
from tianyi.models.png_video import encode_frames

if __name__ == "__main__":
    run_image_workflow(
        Path(__file__).resolve().parent,
        __doc__,
        image_node="97",
        prompt_node="93",
        seed_nodes=("86",),
        seed_field="noise_seed",
        save_node="120",
        copy_input=True,
        encode=partial(encode_frames, fps=16, crf=18, ffmpeg="ffmpeg"),
    )
