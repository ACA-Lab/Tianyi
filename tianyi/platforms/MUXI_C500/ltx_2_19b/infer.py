"""Generate video and audio with LTX-2 19B on MetaX C500."""

from pathlib import Path

from tianyi.models.comfy_video import run_text_workflow

MODEL_DIR = Path(__file__).resolve().parents[3] / "models/ltx_2_19b"

if __name__ == "__main__":
    run_text_workflow(
        MODEL_DIR,
        "5",
        __doc__,
        extra_server_args=(
            "--front-end-root",
            "/opt/tianyi/comfyui/comfyui_frontend_package/static",
            "--disable-dynamic-vram",
            "--database-url",
            "sqlite:////dev/shm/ltx-comfyui.db",
            "--disable-all-custom-nodes",
            "--whitelist-custom-nodes",
            "LTXVideoDecode",
        ),
    )
