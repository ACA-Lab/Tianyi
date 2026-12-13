"""Animate a reference image with Self-Forcing 2.1 I2V 1.3B F16 GGUF on MetaX C500."""

from functools import partial
from pathlib import Path

from tianyi.models.comfy_video import run_image_to_video
from tianyi.models.ltxv_webp import encode_webp_h264

MODEL = Path(__file__).resolve().parents[3] / "models/self_forcing_21_i2v_f16"
FFMPEG = "/opt/tianyi/ltx23/imageio_ffmpeg/binaries/ffmpeg-linux-x86_64-v7.0.2"

if __name__ == "__main__":
    run_image_to_video(
        MODEL,
        __doc__,
        image_node="4",
        prompt_node="5",
        seed_nodes=("9",),
        seed_field="seed",
        save_node="12",
        encode=partial(encode_webp_h264, fps=16, crf=10, ffmpeg=FFMPEG, threads=26),
        extra_server_args=(
            "--disable-dynamic-vram",
            "--disable-triton-backend",
            "--disable-all-custom-nodes",
            "--whitelist-custom-nodes",
            "ComfyUI-GGUF",
        ),
    )
