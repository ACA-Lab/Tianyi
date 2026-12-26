"""Animate a reference image with Wan2.2 Animate Q6_K on MetaX C500."""

from pathlib import Path

from tianyi.models.comfy_video import run_image_to_video
from tianyi.models.wan22_animate_q6_k import infer

if __name__ == "__main__":
    run_image_to_video(
        Path(infer.__file__).parent,
        __doc__,
        image_node="7",
        prompt_node="5",
        seed_nodes=("10",),
        seed_field="seed",
        save_node="13",
        extra_server_args=(
            "--front-end-root",
            "/opt/tianyi/comfyui/comfyui_frontend_package/static",
            "--disable-dynamic-vram",
            "--lowvram",
            "--disable-async-offload",
            "--reserve-vram",
            "8",
            "--disable-all-custom-nodes",
            "--whitelist-custom-nodes",
            "ComfyUI-GGUF",
        ),
    )
