"""Generate a video with LTX-2.3 Dev FP8 on MLU590."""

from pathlib import Path

from tianyi.models.comfy_video import run_text_workflow
from tianyi.platforms.MLU_590.comfy_ltx import headless_server

MODEL = Path(__file__).resolve().parents[3] / "models/ltx23_dev_fp8"


if __name__ == "__main__":
    run_text_workflow(
        MODEL,
        "5",
        __doc__,
        prepare_adapter=headless_server,
        server_module="tianyi.platforms.MLU_590.ltx23_dev_fp8.server",
    )
