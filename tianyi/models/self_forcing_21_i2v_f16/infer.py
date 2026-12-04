"""Animate reference images with the F16 Self-Forcing 2.1 checkpoint."""

from functools import partial
from pathlib import Path

from tianyi.models.comfy_video import run_image_to_video
from tianyi.models.ltxv_webp import encode_webp

if __name__ == "__main__":
    run_image_to_video(
        Path(__file__).resolve().parent,
        __doc__,
        image_node="4",
        prompt_node="5",
        seed_nodes=("9",),
        seed_field="seed",
        save_node="12",
        encode=partial(encode_webp, fps=16),
    )
