"""Generate clips with the LTX 2.3 FP8 checkpoint and distilled LoRA on MLU590."""

from pathlib import Path

from tianyi.models.comfy_video import run_text_to_video
from tianyi.platforms.MLU_590.comfy_ltx import prepare_native_server

if __name__ == "__main__":
    models = Path(__file__).resolve().parents[3] / "models"
    run_text_to_video(
        models / "ltx23_quants",
        "4",
        __doc__,
        prepare_native_server,
        server_module="tianyi.platforms.MLU_590.ltx23_quants.server",
    )
