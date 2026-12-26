"""Launch the shared LTXV GGUF workflows with C500 memory settings."""

from pathlib import Path

from tianyi.models.comfy_video import run_image_to_video
from tianyi.models.ltxv_webp import encode_webp


def run_ltxv_gguf(model_name, description, *, load_workflow=None, custom_nodes=()):
    run_image_to_video(
        Path(__file__).resolve().parents[2] / "models" / model_name,
        description,
        image_node="78",
        load_workflow=load_workflow,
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
            *custom_nodes,
        ],
    )
