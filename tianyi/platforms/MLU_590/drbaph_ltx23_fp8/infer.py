"""Generate video and audio with Drbaph LTX-2.3 FP8 on MLU590."""

from pathlib import Path

from tianyi.models.comfy_video import run_image_workflow
from tianyi.platforms.MLU_590.comfy_ltx import headless_server

if __name__ == "__main__":
    run_image_workflow(
        Path(__file__).resolve().parents[3] / "models/drbaph_ltx23_fp8",
        __doc__,
        image_node="269",
        prompt_node="319",
        prompt_key="value",
        seed_nodes=("277",),
        save_node="75",
        prepare_adapter=headless_server,
        server_module="tianyi.platforms.MLU_590.drbaph_ltx23_fp8.server",
    )
