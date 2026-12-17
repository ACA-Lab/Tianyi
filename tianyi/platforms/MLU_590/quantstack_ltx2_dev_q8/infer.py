"""Generate audio and video with QuantStack LTX-2 Dev Q8_0 on MLU590."""

from functools import partial
from pathlib import Path

from tianyi.models.comfy_video import run_text_workflow
from tianyi.platforms.MLU_590.comfy_ltx import prepare_ancestral_gguf_server

if __name__ == "__main__":
    models = Path(__file__).resolve().parents[3] / "models"
    run_text_workflow(
        models / "quantstack_ltx2_dev_q8",
        "4",
        __doc__,
        partial(
            prepare_ancestral_gguf_server, nodes=Path(__file__).with_name("nodes.py")
        ),
        server_module="tianyi.platforms.MLU_590.ltx23_style_server",
    )
