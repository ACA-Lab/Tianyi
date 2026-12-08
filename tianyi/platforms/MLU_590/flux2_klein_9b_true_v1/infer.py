"""Edit an RGB image with Flux2-Klein-9B-True-V1 on MLU590."""

from pathlib import Path

from tianyi.models.comfy_video import run_image_workflow
from tianyi.platforms.MLU_590.comfy_ltx import headless_server

MODEL = Path(__file__).resolve().parents[3] / "models/flux2_klein_9b_true_v1"

if __name__ == "__main__":
    run_image_workflow(
        MODEL,
        __doc__,
        image_node="76",
        prompt_node="75:74",
        prompt_key="text",
        seed_nodes=("75:64",),
        seed_field="noise_seed",
        save_node="9",
        prepare_adapter=headless_server,
        copy_input=True,
    )
