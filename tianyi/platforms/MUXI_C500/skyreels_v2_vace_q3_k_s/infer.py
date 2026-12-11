"""Animate a reference image with SkyReels V2 VACE Q3_K_S on MetaX C500."""

from functools import partial
from pathlib import Path

from tianyi.models.comfy_video import run_image_to_video
from tianyi.models.ltxv_webp import encode_webp_h264

MODEL = Path(__file__).resolve().parents[3] / "models/skyreels_v2_vace_q3_k_s"
FFMPEG = "/opt/tianyi/ltx23/imageio_ffmpeg/binaries/ffmpeg-linux-x86_64-v7.0.2"

if __name__ == "__main__":
    run_image_to_video(
        MODEL,
        __doc__,
        image_node="6",
        prompt_node="4",
        seed_nodes=("9",),
        seed_field="seed",
        save_node="11",
        encode=partial(encode_webp_h264, fps=16, crf=10, ffmpeg=FFMPEG, threads=15),
        extra_server_args=(
            "--disable-all-custom-nodes",
            "--whitelist-custom-nodes",
            "ComfyUI-GGUF",
        ),
    )
