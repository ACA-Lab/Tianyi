"""Run LTX 2.3 Dev Q4_K_M on MLU590."""

from pathlib import Path

from tianyi.models.comfy_video import run_text_to_video
from tianyi.platforms.MLU_590.comfy_ltx import prepare_ancestral_gguf_server

if __name__ == "__main__":
    models = Path(__file__).resolve().parents[3] / "models"
    run_text_to_video(
        models / "ltx23_dev_gguf", "4", __doc__, prepare_ancestral_gguf_server
    )
