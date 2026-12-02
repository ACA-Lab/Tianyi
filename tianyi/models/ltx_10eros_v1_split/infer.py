"""Animate an image with LTX 2.3 10Eros v1 FP8 Split."""

from pathlib import Path

from tianyi.models.comfy_video import run_image_to_video

if __name__ == "__main__":
    run_image_to_video(
        Path(__file__).resolve().parent, __doc__, image_node="8", prompt_node="4"
    )
