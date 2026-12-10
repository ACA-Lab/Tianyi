"""Generate video with LTX-2 Camera Control Jib Down on MetaX C500."""

from pathlib import Path

from tianyi.models.comfy_video import run_text_to_video

MODEL_DIR = Path(__file__).resolve().parents[3] / "models/ltx2_camera_jib_down"

if __name__ == "__main__":
    run_text_to_video(
        MODEL_DIR,
        "5",
        __doc__,
        extra_server_args=(
            "--disable-dynamic-vram",
            "--disable-all-custom-nodes",
            "--whitelist-custom-nodes",
            "LTXVideoDecode",
            "distill.py",
        ),
    )
