"""Animate a reference image with Wan2.1 Fun InP 14B Q4_K_M on MetaX C500."""

from functools import partial
from pathlib import Path

from tianyi.models.comfy_video import run_image_to_video
from tianyi.models.ltxv_webp import encode_webp_h264
from tianyi.models.wan21_fun_inp_14b_q4_k_m import infer

if __name__ == "__main__":
    run_image_to_video(
        Path(infer.__file__).parent,
        __doc__,
        copy_input=True,
        image_node="11",
        prompt_node="4",
        seed_nodes=("8",),
        seed_field="seed",
        save_node="10",
        extra_server_args=(
            "--disable-all-custom-nodes",
            "--whitelist-custom-nodes",
            "ComfyUI-GGUF",
        ),
        encode=partial(
            encode_webp_h264,
            fps=16,
            preset="fast",
            faststart=True,
            ffmpeg="/opt/tianyi/ffmpeg42/bin/ffmpeg",
            threads=15,
        ),
    )
