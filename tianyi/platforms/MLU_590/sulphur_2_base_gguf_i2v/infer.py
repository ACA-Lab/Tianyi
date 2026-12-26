"""Animate a reference image with the two-stage Sulphur 2 Base GGUF workflow."""

from pathlib import Path

from tianyi.models.comfy_video import run_image_workflow
from tianyi.platforms.MLU_590.comfy_ltx import prepare_gguf_server

if __name__ == "__main__":
    models = Path(__file__).resolve().parents[3] / "models"
    run_image_workflow(
        models / "sulphur_2_base_gguf_i2v",
        __doc__,
        image_node="67",
        prompt_node="29",
        prompt_key="value",
        seed_nodes=("2",),
        save_node="45",
        prepare_adapter=prepare_gguf_server,
        server_module=f"{__package__}.server",
    )
