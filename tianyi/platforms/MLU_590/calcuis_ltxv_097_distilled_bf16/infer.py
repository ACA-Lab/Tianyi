"""Animate a reference image with LTX-Video 0.9.7 Distilled BF16 on MLU590."""

from pathlib import Path

from tianyi.models.comfy_video import run_image_workflow
from tianyi.models.ltxv_webp import encode_webp
from tianyi.platforms.MLU_590.comfy_ltx_legacy import prepare_server

if __name__ == "__main__":
    run_image_workflow(
        Path(__file__).resolve().parents[3] / "models/calcuis_ltxv_097_distilled_bf16",
        __doc__,
        image_node="2000",
        prompt_node="6",
        seed_nodes=("72",),
        save_node="41",
        prepare_adapter=prepare_server,
        encode=encode_webp,
        server_module="tianyi.platforms.MLU_590.comfy_ltx_legacy",
    )
