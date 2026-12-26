"""Generate a checkerboard preview and RGBA frames with Wan-Alpha on MLU590."""

from pathlib import Path

from tianyi.models.comfy_video import run_text_workflow
from tianyi.models.wan_alpha_comfy.infer import export_video
from tianyi.platforms.MLU_590.comfy_ltx import prepare_native_server

if __name__ == "__main__":
    run_text_workflow(
        Path(__file__).resolve().parents[3] / "models/wan_alpha_comfy",
        "6",
        __doc__,
        prepare_adapter=prepare_native_server,
        seed_nodes=("3",),
        seed_field="seed",
        save_node="73",
        encode=export_video,
        server_module="tianyi.platforms.MLU_590.wan_alpha_comfy.server",
    )
