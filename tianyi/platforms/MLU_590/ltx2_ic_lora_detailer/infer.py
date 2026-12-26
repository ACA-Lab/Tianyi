"""Animate a reference frame with the LTX-2 Detailer adapter on MLU590."""

from pathlib import Path

from tianyi.models.comfy_video import run_image_workflow
from tianyi.platforms.MLU_590.comfy_ltx import headless_server

if __name__ == "__main__":
    run_image_workflow(
        Path(__file__).resolve().parents[3] / "models/ltx2_ic_lora_detailer",
        __doc__,
        image_node="24",
        prompt_node="5",
        copy_input=True,
        prepare_adapter=headless_server,
        server_module="tianyi.platforms.MLU_590.ltx2_ic_lora_detailer.server",
    )
