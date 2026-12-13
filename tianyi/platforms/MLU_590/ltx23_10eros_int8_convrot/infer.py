"""Animate a reference image with 10Eros v1.4 INT8 ConvRot on MLU590."""

from pathlib import Path

from tianyi.models.comfy_video import run_image_workflow
from tianyi.platforms.MLU_590.comfy_ltx import prepare_native_server

MODEL = Path(__file__).resolve().parents[3] / "models/ltx23_10eros_int8_convrot"

if __name__ == "__main__":
    run_image_workflow(
        MODEL,
        __doc__,
        image_node="8",
        prompt_node="4",
        seed_nodes=("14",),
        save_node="23",
        copy_input=True,
        prepare_adapter=prepare_native_server,
    )
