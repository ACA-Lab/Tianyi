"""Animate a still image with LTX 2.3 10Eros v1 FP8 Split on MetaX C500."""

from pathlib import Path

from tianyi.models.comfy_video import run_image_to_video
from tianyi.models.ltx_10eros_v1_split import infer

if __name__ == "__main__":
    run_image_to_video(
        Path(infer.__file__).parent,
        __doc__,
        image_node="8",
        prompt_node="4",
        copy_input=True,
        extra_server_args=(
            "--front-end-root",
            "/opt/tianyi/comfyui/comfyui_frontend_package/static",
            "--disable-all-custom-nodes",
            "--disable-dynamic-vram",
        ),
    )
