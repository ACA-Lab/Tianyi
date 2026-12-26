"""Generate video and audio with Sulphur 2 Distilled FP8 on MetaX C500."""

from pathlib import Path

from tianyi.models.comfy_video import run_text_workflow

MODEL_DIR = Path(__file__).resolve().parents[3] / "models/sulphur_2_distilled_fp8"

if __name__ == "__main__":
    run_text_workflow(
        MODEL_DIR,
        "4",
        __doc__,
        extra_server_args=(
            "--front-end-root",
            "/opt/tianyi/comfyui/comfyui_frontend_package/static",
            "--disable-dynamic-vram",
            "--disable-all-custom-nodes",
        ),
    )
