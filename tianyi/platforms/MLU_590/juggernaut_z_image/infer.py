"""Generate images with Juggernaut Z-Image V1 on MLU590."""

from pathlib import Path

from tianyi.models.comfy_video import run_text_workflow
from tianyi.platforms.MLU_590.comfy_ltx import prepare_native_server

if __name__ == "__main__":
    model = Path(__file__).resolve().parents[3] / "models/juggernaut_z_image"
    run_text_workflow(
        model,
        "4",
        __doc__,
        prepare_adapter=prepare_native_server,
        seed_nodes=("7",),
        seed_field="seed",
        save_node="10",
        output_prefix="image",
        server_module="tianyi.platforms.MLU_590.comfy_z_image_server",
    )
