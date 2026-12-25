"""Generate video and audio with Sulphur 2 Base on MetaX C500."""

from pathlib import Path

from tianyi.models.comfy_video import run_text_workflow

if __name__ == "__main__":
    run_text_workflow(
        Path(__file__).resolve().parents[3] / "models/sulphur_2_base",
        "30",
        __doc__,
        seed_nodes=("2",),
        save_node="45",
        extra_server_args=(
            "--front-end-root",
            "/opt/tianyi/comfyui/comfyui_frontend_package/static",
            "--disable-dynamic-vram",
            "--use-pytorch-cross-attention",
            "--disable-all-custom-nodes",
            "--whitelist-custom-nodes",
            "sulphur.py",
        ),
    )
