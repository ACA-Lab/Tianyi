"""Animate a reference image with Wan2.1 HuMo 17B Q4_K_S on MetaX C500."""

from pathlib import Path

from tianyi.models.comfy_video import run_image_workflow
from tianyi.models.wan21_humo_17b_q4_k_s import infer

if __name__ == "__main__":
    run_image_workflow(
        Path(infer.__file__).parent,
        __doc__,
        image_node="4",
        prompt_node="5",
        seed_nodes=("11",),
        save_node="14",
        copy_input=True,
        extra_server_args=(
            "--front-end-root",
            "/opt/tianyi/comfyui/comfyui_frontend_package/static",
            "--disable-dynamic-vram",
            "--use-pytorch-cross-attention",
            "--fp16-unet",
            "--bf16-vae",
            "--fp16-text-enc",
        ),
    )
