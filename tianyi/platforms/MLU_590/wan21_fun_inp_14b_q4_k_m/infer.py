"""Animate a reference image with Wan2.1 Fun InP 14B Q4_K_M on MLU590."""

from functools import partial

from tianyi.models.ltxv_webp import encode_webp_h264
from tianyi.platforms.MLU_590.wan_gguf import run_i2v

if __name__ == "__main__":
    run_i2v(
        "wan21_fun_inp_14b_q4_k_m",
        __doc__,
        server_args=(
            "--reserve-vram",
            "2",
            "--disable-cuda-malloc",
            "--async-offload",
            "1",
            "--disable-dynamic-vram",
            "--use-pytorch-cross-attention",
            "--fp16-unet",
            "--bf16-vae",
            "--fp16-text-enc",
        ),
        copy_input=True,
        image_node="11",
        prompt_node="4",
        seed_nodes=("8",),
        seed_field="seed",
        save_node="10",
        encode=partial(
            encode_webp_h264,
            fps=16,
            preset="fast",
            faststart=True,
            ffmpeg="/opt/tianyi/ffmpeg42/bin/ffmpeg",
        ),
    )
