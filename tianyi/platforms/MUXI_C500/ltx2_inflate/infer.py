"""Generate video and audio with LTX-2 Inflate It on MetaX C500."""

from pathlib import Path

from tianyi.models.comfy_video import run_image_to_video

MODEL_DIR = Path(__file__).resolve().parents[3] / "models/ltx2_inflate"

if __name__ == "__main__":
    run_image_to_video(
        MODEL_DIR,
        __doc__,
        image_node="24",
        prompt_node="5",
        restart_server=True,
        extra_server_args=(
            "--disable-dynamic-vram",
            "--disable-all-custom-nodes",
            "--whitelist-custom-nodes",
            "LTXVideoDecode",
            "distill.py",
        ),
    )
