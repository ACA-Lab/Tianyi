"""Animate a reference image with the BF16 LTX-Video 0.9 2B checkpoint."""

from functools import partial
from pathlib import Path

from tianyi.models.comfy_video import run_image_workflow
from tianyi.models.png_video import encode_frames

if __name__ == "__main__":
    run_image_workflow(
        Path(__file__).resolve().parent,
        __doc__,
        image_node="15",
        prompt_node="4",
        seed_nodes=("7",),
        save_node="9",
        copy_input=True,
        encode=partial(encode_frames, fps=25),
    )
