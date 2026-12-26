"""Generate audio and video with Vantage LTX-2.3 Dev Q4_K_M on MLU590."""

from functools import partial
from pathlib import Path

from tianyi.models.comfy_video import run_text_workflow
from tianyi.platforms.MLU_590.comfy_ltx import prepare_ancestral_gguf_server

if __name__ == "__main__":
    models = Path(__file__).resolve().parents[3] / "models"
    run_text_workflow(
        models / "vantage_ltx23_dev_q4",
        "4",
        __doc__,
        partial(prepare_ancestral_gguf_server, nodes="ltx_gguf_nodes.py"),
        server_module="tianyi.platforms.MLU_590.ltx23_style_server",
    )
