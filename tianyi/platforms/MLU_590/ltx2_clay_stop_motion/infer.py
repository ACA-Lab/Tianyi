"""Generate a clay stop-motion video with LTX-2 19B on MLU590."""

from pathlib import Path

from tianyi.models.comfy_video import run_text_workflow
from tianyi.models.ltx19_t2v import load_workflow
from tianyi.platforms.MLU_590.comfy_ltx import headless_server

MODEL = Path(__file__).resolve().parents[3] / "models/ltx2_clay_stop_motion"

if __name__ == "__main__":
    run_text_workflow(
        MODEL,
        "5",
        __doc__,
        prepare_adapter=headless_server,
        load_workflow=load_workflow,
        server_module="tianyi.platforms.MLU_590.ltx19_server",
    )
