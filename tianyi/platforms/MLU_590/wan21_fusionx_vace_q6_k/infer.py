"""Animate a reference image with Wan2.1 FusionX VACE Q6_K on MLU590."""

from functools import partial

from imageio_ffmpeg import get_ffmpeg_exe

from tianyi.models.ltxv_webp import encode_webp_h264
from tianyi.platforms.MLU_590.wan_gguf import run_i2v

if __name__ == "__main__":
    run_i2v(
        "wan21_fusionx_vace_q6_k",
        __doc__,
        server_args=("--reserve-vram", "6", "--disable-smart-memory", "--highvram"),
        copy_input=True,
        image_node="4",
        prompt_node="5",
        seed_nodes=("9",),
        seed_field="seed",
        save_node="12",
        encode=partial(encode_webp_h264, fps=16, ffmpeg=get_ffmpeg_exe()),
    )
