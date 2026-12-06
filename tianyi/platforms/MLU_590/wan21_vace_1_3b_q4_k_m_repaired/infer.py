"""Animate a reference image with the repaired Wan2.1 VACE 1.3B on MLU590."""

from functools import partial

from imageio_ffmpeg import get_ffmpeg_exe

from tianyi.models.ltxv_webp import encode_webp_h264
from tianyi.models.wan21_vace_1_3b_q4_k_m_repaired.checkpoint import prepare_checkpoint
from tianyi.platforms.MLU_590.comfy_ltx import headless_server
from tianyi.platforms.MLU_590.wan_gguf import run_i2v


def prepare(work, config):
    prepare_checkpoint(work, config)
    headless_server(work, config)


if __name__ == "__main__":
    run_i2v(
        "wan21_vace_1_3b_q4_k_m_repaired",
        __doc__,
        server_args=("--reserve-vram", "6", "--disable-smart-memory", "--highvram"),
        prepare_adapter=prepare,
        copy_input=True,
        image_node="6",
        prompt_node="4",
        seed_nodes=("9",),
        seed_field="seed",
        save_node="11",
        encode=partial(encode_webp_h264, fps=16, ffmpeg=get_ffmpeg_exe()),
    )
