"""Animate a reference image with the experimental LingBot 1.3B workflow."""

from functools import partial
from pathlib import Path

from tianyi.models.comfy_video import run_image_workflow
from tianyi.models.ltxv_webp import encode_webp_h264

if __name__ == "__main__":
    run_image_workflow(
        Path(__file__).resolve().parent,
        __doc__,
        image_node="1",
        prompt_node="3",
        prompt_key="prompt",
        seed_nodes=("4",),
        seed_field="seed",
        save_node="5",
        copy_input=True,
        encode=partial(encode_webp_h264, fps=24, faststart=True),
    )
