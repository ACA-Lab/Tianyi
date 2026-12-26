"""Animate a reference image with Calcuis LTX-Video 0.9.7 Distilled BF16 on MetaX C500."""

from functools import partial
from pathlib import Path

from tianyi.models.comfy_video import run_image_workflow
from tianyi.models.ltxv_webp import encode_webp_h264

MODEL = Path(__file__).resolve().parents[3] / "models/calcuis_ltxv_097_distilled_bf16"
FFMPEG = "/opt/tianyi/ltx23/imageio_ffmpeg/binaries/ffmpeg-linux-x86_64-v7.0.2"

if __name__ == "__main__":
    run_image_workflow(
        MODEL,
        __doc__,
        image_node="2000",
        prompt_node="6",
        seed_nodes=("72",),
        save_node="41",
        encode=partial(encode_webp_h264, fps=24, crf=10, ffmpeg=FFMPEG, threads=14),
        extra_server_args=(
            "--disable-cuda-malloc",
            "--disable-smart-memory",
            "--async-offload",
            "1",
            "--disable-triton-backend",
            "--disable-all-custom-nodes",
            "--whitelist-custom-nodes",
            "ComfyUI-GGUF",
        ),
    )
