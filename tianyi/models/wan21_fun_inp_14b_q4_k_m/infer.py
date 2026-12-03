"""Generate a video with Wan2.1 Fun InP 14B Q4_K_M."""

from functools import partial
from pathlib import Path

from tianyi.models.comfy_video import run_image_to_video
from tianyi.models.ltxv_webp import encode_webp_h264

if __name__ == "__main__":
    run_image_to_video(
        Path(__file__).resolve().parent,
        __doc__,
        copy_input=True,
        image_node="11",
        prompt_node="4",
        seed_nodes=("8",),
        seed_field="seed",
        save_node="10",
        encode=partial(encode_webp_h264, fps=16, preset="fast", faststart=True),
    )
