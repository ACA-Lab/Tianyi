"""Generate a video with Wan2.1 VACE 14B Q6_K on MLU590."""

from pathlib import Path

from tianyi.models.comfy_video import run_text_workflow
from tianyi.platforms.MLU_590.wan_quantstack import prepare_server

if __name__ == "__main__":
    run_text_workflow(
        Path(__file__).resolve().parents[3] / "models/wan21_vace_q6_k",
        "6",
        __doc__,
        prepare_adapter=prepare_server,
        seed_nodes=("3",),
        seed_field="seed",
        save_node="114",
        server_module="tianyi.platforms.MLU_590.wan_quantstack",
    )
