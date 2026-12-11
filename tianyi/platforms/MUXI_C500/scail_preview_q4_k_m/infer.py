"""Generate a motion-driven video with SCAIL-Preview Q4_K_M on MetaX C500."""

from pathlib import Path

from imageio_ffmpeg import get_ffmpeg_exe

from tianyi.models.comfy_video import image_requests
from tianyi.models.scail_video import generate

MODEL_DIR = Path(__file__).resolve().parents[3] / "models/scail_preview_q4_k_m"

if __name__ == "__main__":
    generate(
        MODEL_DIR,
        image_requests(__doc__, with_control=True),
        ffmpeg=get_ffmpeg_exe(),
        extra_server_args=(
            "--disable-dynamic-vram",
            "--disable-all-custom-nodes",
            "--whitelist-custom-nodes",
            "ComfyUI-GGUF",
            "image_batch.py",
        ),
    )
