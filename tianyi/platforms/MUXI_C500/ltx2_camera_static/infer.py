"""Generate video with LTX-2 Camera Control Static on MetaX C500."""

from pathlib import Path

from tianyi.models.comfy_video import run_text_to_video

MODEL_DIR = Path(__file__).resolve().parents[3] / "models/ltx2_camera_static"

if __name__ == "__main__":
    run_text_to_video(
        MODEL_DIR,
        "5",
        __doc__,
        server_args=(
            "--disable-dynamic-vram",
            "--disable-cuda-malloc",
            "--disable-smart-memory",
            "--async-offload",
            "1",
            "--reserve-vram",
            "12",
            "--cpu-vae",
            "--disable-all-custom-nodes",
            "--whitelist-custom-nodes",
            "LTXVideoDecode",
            "distill.py",
        ),
    )
