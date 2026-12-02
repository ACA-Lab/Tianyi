"""Animate a reference image with LTXV 0.9.6 Distilled Q4_K_M."""

from pathlib import Path

from tianyi.models.comfy_video import run_image_to_video
from tianyi.models.ltxv_webp import encode_webp

if __name__ == "__main__":
    run_image_to_video(
        Path(__file__).resolve().parent,
        __doc__,
        image_node="78",
        prompt_node="6",
        seed_nodes=("72",),
        save_node="41",
        encode=encode_webp,
    )
