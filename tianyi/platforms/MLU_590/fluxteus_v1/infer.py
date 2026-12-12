"""Run Fluxteus v1 on MLU590 with the A100 ComfyUI workflow."""

from pathlib import Path

from tianyi.models.comfy_video import run_text_workflow
from tianyi.platforms.MLU_590.comfy_ltx import prepare_native_server

if __name__ == "__main__":
    run_text_workflow(
        Path(__file__).resolve().parents[3] / "models/fluxteus_v1",
        "4",
        __doc__,
        prepare_adapter=prepare_native_server,
        seed_nodes=("7",),
        seed_field="seed",
        save_node="9",
        output_prefix="image",
    )
