"""Animate a reference image with LTXV 0.9 Q4_K_M on MetaX C500."""

from pathlib import Path

from tianyi.models.comfy_video import run_image_to_video
from tianyi.models.ltxv_webp import encode_webp

if __name__ == "__main__":
    run_image_to_video(
        Path(__file__).resolve().parents[3] / "models" / "ltxv_09_q4_k_m",
        __doc__,
        image_node="78",
        prompt_node="6",
        seed_nodes=("72",),
        save_node="41",
        encode=encode_webp,
        server_args=[
            "--reserve-vram",
            "6",
            "--disable-cuda-malloc",
            "--disable-smart-memory",
            "--async-offload",
            "1",
            "--disable-all-custom-nodes",
            "--whitelist-custom-nodes",
            "ComfyUI-GGUF",
        ],
    )
