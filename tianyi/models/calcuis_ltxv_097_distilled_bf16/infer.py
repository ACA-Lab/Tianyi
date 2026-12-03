"""Animate a reference image with the distilled LTX-Video 0.9.7 BF16 GGUF."""

from pathlib import Path

from tianyi.models.comfy_video import run_image_workflow
from tianyi.models.ltxv_webp import encode_webp

if __name__ == "__main__":
    run_image_workflow(
        Path(__file__).resolve().parent,
        __doc__,
        image_node="2000",
        prompt_node="6",
        seed_nodes=("72",),
        save_node="41",
        encode=encode_webp,
    )
