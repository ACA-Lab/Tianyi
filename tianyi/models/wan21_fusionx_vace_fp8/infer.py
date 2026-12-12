"""Generate a video with Wan2.1 FusionX VACE FP8."""

from functools import partial
from pathlib import Path

from tianyi.models.comfy_video import run_image_to_video
from tianyi.models.ltxv_webp import encode_webp

if __name__ == "__main__":
    run_image_to_video(
        Path(__file__).resolve().parent,
        __doc__,
        image_node="6",
        prompt_node="4",
        seed_nodes=("9",),
        seed_field="seed",
        save_node="11",
        encode=partial(encode_webp, fps=16),
        server_module="tianyi.models.wan_comfy_server",
    )
