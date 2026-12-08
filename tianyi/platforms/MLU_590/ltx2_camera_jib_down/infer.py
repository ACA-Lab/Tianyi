"""Generate an LTX-2 clip with a descending camera."""

from pathlib import Path

from tianyi.models.comfy_video import run_text_to_video
from tianyi.platforms.MLU_590.comfy_ltx import headless_server

MODEL = Path(__file__).resolve().parents[3] / "models/ltx2_camera_jib_down"


if __name__ == "__main__":
    run_text_to_video(MODEL, "5", __doc__, headless_server)
