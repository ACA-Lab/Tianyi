"""Edit one image with the FLUX.2 Klein 9B KV FP8 workflow on MLU590."""

from pathlib import Path

from tianyi.models.comfy_video import run_image_workflow
from tianyi.platforms.MLU_590.comfy_ltx import headless_server

if __name__ == "__main__":
    models = Path(__file__).resolve().parents[3] / "models"
    run_image_workflow(
        models / "flux2_klein_kv_9b_fp8_edit",
        __doc__,
        image_node="42",
        prompt_node="6",
        seed_nodes=("25",),
        save_node="9",
        copy_input=True,
        prepare_adapter=headless_server,
    )
